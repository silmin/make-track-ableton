"""音源合成とエフェクトの部品。すべて 48 kHz、ステレオは shape (n, 2)。"""

from __future__ import annotations

import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from numba import njit
from scipy import signal

SR = 48000

ROOT = Path(__file__).parent
CORE = Path(
    "/Applications/Ableton Live 12 Suite.app/Contents/App-Resources/Core Library/Samples"
)


def db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def midi_hz(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)


def stereo(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 2 else np.stack([x, x], axis=1)


def mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else x.mean(axis=1)


def pan(x: np.ndarray, pos: float) -> np.ndarray:
    """モノラル信号を等パワーで定位する（pos: -1 左 〜 +1 右）。"""
    a = (pos + 1.0) * np.pi / 4.0
    return np.stack([x * np.cos(a), x * np.sin(a)], axis=1) * np.sqrt(2.0)


def fade(x: np.ndarray, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    y = x.copy()
    a, b = int(fade_in * SR), int(fade_out * SR)
    if a > 0:
        ramp = np.linspace(0.0, 1.0, min(a, len(y)))
        y[: len(ramp)] = (y[: len(ramp)].T * ramp).T
    if b > 0:
        ramp = np.linspace(1.0, 0.0, min(b, len(y)))
        y[-len(ramp) :] = (y[-len(ramp) :].T * ramp).T
    return y


def true_peak(x: np.ndarray) -> float:
    return float(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max())


def _k_weight(x: np.ndarray) -> np.ndarray:
    """BS.1770 の K 特性のフィルター（48 kHz 用の係数）。"""
    y = signal.lfilter(
        [1.53512485958697, -2.69169618940638, 1.19839281085285],
        [1.0, -1.69065929318241, 0.73248077421585],
        x,
        axis=0,
    )
    return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=0)


def loudness(x: np.ndarray) -> float:
    """BS.1770 の K 特性での音量（ゲートなし、LUFS 相当）。"""
    power = (_k_weight(x) ** 2).mean(axis=0).sum()
    return -0.691 + 10.0 * np.log10(max(power, 1e-12))


def integrated(x: np.ndarray) -> float:
    """EBU R128 の、曲全体の音量（ゲートあり、LUFS）。measure.py の LUFS と同じ測り方。

    0.4 秒の区間を 0.1 秒ずつずらして測り、-70 LUFS 以下の区間と、残りの平均より 10 LU 以上小さい区間を
    除いて平均する。静かな場面や余韻があっても値が下がらない。
    """
    square = np.concatenate([[0.0], np.cumsum((_k_weight(stereo(x)) ** 2).sum(axis=1))])
    size, hop = int(0.4 * SR), int(0.1 * SR)
    starts = np.arange(0, len(x) - size + 1, hop)
    power = (square[starts + size] - square[starts]) / size
    power = power[power > 10.0 ** ((-70.0 + 0.691) / 10.0)]
    if len(power) == 0:
        return -70.0
    power = power[power > power.mean() * 0.1]
    return -0.691 + 10.0 * np.log10(power.mean())


# ---------------------------------------------------------------- オシレーター


@njit(cache=True)
def _saw_stack(freq, n, ratios, phases, gl, gr, outl, outr):
    for v in range(len(ratios)):
        dt = freq * ratios[v] / SR
        ph = phases[v]
        for i in range(n):
            ph += dt
            if ph >= 1.0:
                ph -= 1.0
            s = 2.0 * ph - 1.0
            if ph < dt:  # polyBLEP で折り返し雑音を抑える
                t = ph / dt
                s -= t + t - t * t - 1.0
            elif ph > 1.0 - dt:
                t = (ph - 1.0) / dt
                s -= t * t + t + t + 1.0
            outl[i] += s * gl[v]
            outr[i] += s * gr[v]


_SUPERSAW_OFFSETS = np.array([-1.0, -0.572, -0.177, 0.0, 0.181, 0.565, 0.977])
_SUPERSAW_PANS = np.array([-1.0, 0.7, -0.4, 0.0, 0.4, -0.7, 1.0])
_SUPERSAW_GAINS = np.array([0.7, 0.8, 0.9, 1.0, 0.9, 0.8, 0.7])


def supersaw(
    freq: float, n: int, rng: np.random.Generator, detune_cents: float = 22.0, spread: float = 1.0
) -> np.ndarray:
    """少しずつピッチをずらしたノコギリ波 7 本を左右に散らして重ねる。"""
    ratios = 2.0 ** (_SUPERSAW_OFFSETS * detune_cents / 1200.0)
    angle = (_SUPERSAW_PANS * spread + 1.0) * np.pi / 4.0
    gl = _SUPERSAW_GAINS * np.cos(angle)
    gr = _SUPERSAW_GAINS * np.sin(angle)
    outl, outr = np.zeros(n), np.zeros(n)
    _saw_stack(freq, n, ratios, rng.random(7), gl, gr, outl, outr)
    return np.stack([outl, outr], axis=1) / 2.6


@njit(cache=True)
def _saw_var(freqs, phase):
    out = np.empty(len(freqs))
    ph = phase
    for i in range(len(freqs)):
        dt = freqs[i] / SR
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
        s = 2.0 * ph - 1.0
        if ph < dt:
            t = ph / dt
            s -= t + t - t * t - 1.0
        elif ph > 1.0 - dt:
            t = (ph - 1.0) / dt
            s -= t * t + t + t + 1.0
        out[i] = s
    return out


def saw(freq, n: int, phase: float = 0.0) -> np.ndarray:
    freqs = np.full(n, float(freq)) if np.isscalar(freq) else np.asarray(freq, dtype=float)
    return _saw_var(freqs, phase)


def square(freq: float, n: int, phase: float = 0.0, pw: float = 0.5) -> np.ndarray:
    """ノコギリ波 2 本の差で作る矩形波。"""
    freqs = np.full(n, float(freq))
    return (_saw_var(freqs, phase) - _saw_var(freqs, (phase + pw) % 1.0)) * 0.5


def sine(freq, n: int, phase: float = 0.0) -> np.ndarray:
    if np.isscalar(freq):
        return np.sin(2 * np.pi * (freq * np.arange(n) / SR + phase))
    return np.sin(2 * np.pi * (np.cumsum(freq) / SR + phase))


# ---------------------------------------------------------------- エンベロープ


def noise(n: int, seed: int) -> np.ndarray:
    """ステレオのホワイトノイズ。seed が同じなら同じ波形になる。"""
    return np.random.default_rng(seed).standard_normal((n, 2))


def adsr(n: int, gate: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """a, d, r は秒。gate サンプルでノートオフ。"""
    t = np.arange(n) / SR
    env = np.where(t < a, t / max(a, 1e-6), s + (1.0 - s) * np.exp(-(t - a) / max(d, 1e-6)))
    g = min(gate, n - 1)
    level = env[g]
    tail = t[g:] - t[g]
    env[g:] = level * np.exp(-tail / max(r, 1e-6))
    return env


# ---------------------------------------------------------------- フィルター


@njit(cache=True)
def _svf(x, fc, k, mode, out):
    ic1 = 0.0
    ic2 = 0.0
    for i in range(len(x)):
        g = np.tan(np.pi * fc[i] / SR)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        if mode == 0:
            out[i] = v2
        elif mode == 1:
            out[i] = v1
        else:
            out[i] = x[i] - k * v1 - v2


_SVF_MODES = {"lp": 0, "bp": 1, "hp": 2}


def svf(x: np.ndarray, cutoff, q: float = 0.707, mode: str = "lp", poles: int = 2) -> np.ndarray:
    """カットオフを時間変化させられるフィルター（cutoff は Hz のスカラーか配列）。"""
    n = len(x)
    fc = np.full(n, float(cutoff)) if np.isscalar(cutoff) else np.asarray(cutoff, dtype=float)
    fc = np.clip(fc, 20.0, SR * 0.45)
    k = 1.0 / q
    y = x.astype(float)
    for _ in range(poles // 2):
        out = np.empty_like(y)
        if y.ndim == 1:
            _svf(y, fc, k, _SVF_MODES[mode], out)
        else:
            for ch in range(y.shape[1]):
                _svf(np.ascontiguousarray(y[:, ch]), fc, k, _SVF_MODES[mode], out[:, ch])
        y = out
    return y


def hp(x: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, freq, "hp", fs=SR, output="sos"), x, axis=0)


def lp(x: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, freq, "lp", fs=SR, output="sos"), x, axis=0)


def shelf(x: np.ndarray, freq: float, gain_db: float, kind: str = "high") -> np.ndarray:
    """シェルビング EQ（RBJ の双二次フィルター）。"""
    a = 10.0 ** (gain_db / 40.0)
    w = 2 * np.pi * freq / SR
    cos, alpha = np.cos(w), np.sin(w) / 2.0 * np.sqrt(2.0)
    sq = 2.0 * np.sqrt(a) * alpha
    sign = 1.0 if kind == "high" else -1.0
    b0 = a * ((a + 1) + sign * (a - 1) * cos + sq)
    b1 = -sign * 2 * a * ((a - 1) + sign * (a + 1) * cos)
    b2 = a * ((a + 1) + sign * (a - 1) * cos - sq)
    a0 = (a + 1) - sign * (a - 1) * cos + sq
    a1 = sign * 2 * ((a - 1) - sign * (a + 1) * cos)
    a2 = (a + 1) - sign * (a - 1) * cos - sq
    return signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], x, axis=0)


def bell(x: np.ndarray, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """ピーキング EQ。"""
    a = 10.0 ** (gain_db / 40.0)
    w = 2 * np.pi * freq / SR
    alpha = np.sin(w) / (2.0 * q)
    b = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
    return signal.lfilter(np.array(b) / den[0], np.array(den) / den[0], x, axis=0)


# ---------------------------------------------------------------- エフェクト


def saturate(x: np.ndarray, drive: float) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive)


def soft_clip(x: np.ndarray, ceiling: float) -> np.ndarray:
    """ceiling の 7 割までは無加工で、そこから上だけを滑らかに丸める。"""
    knee = ceiling * 0.7
    over = np.abs(x) > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (
        knee + (ceiling - knee) * np.tanh((np.abs(x[over]) - knee) / (ceiling - knee))
    )
    return y


def hard_clip(x: np.ndarray, ceiling: float) -> np.ndarray:
    """ceiling を超えた分を切り落とす。soft_clip より硬く、角のある歪みになる。"""
    return np.clip(x, -ceiling, ceiling)


def fold(x: np.ndarray, ceiling: float) -> np.ndarray:
    """ceiling を超えた分を折り返す（ウェーブフォルダー）。入力が大きいほど倍音が増え、金属的になる。"""
    return ceiling * (1.0 - 4.0 * np.abs(((x / ceiling + 1.0) / 4.0) % 1.0 - 0.5))


def bitcrush(x: np.ndarray, bits: float, hold: int = 1) -> np.ndarray:
    """振幅を bits ビットに丸め、hold サンプルごとに値を止める（サンプルレートが 1/hold になる）。

    ざらついたデジタルの歪み。bits は 4〜10、hold は 2〜12 あたりで使う。
    """
    steps = 2.0 ** (bits - 1.0)
    y = np.round(x * steps) / steps
    return y[np.arange(len(y)) // hold * hold] if hold > 1 else y


def tape_stop(x: np.ndarray, length: int, curve: float = 2.0) -> np.ndarray:
    """最後の length サンプルを、止まっていくレコードのように遅くしてピッチを落とす。長さは変わらない。

    curve が大きいほど、はじめに急に落ちる。止まるまでに使うのは元の音の length / (curve + 1) サンプルぶん。
    """
    length = min(length, len(x) - 1)
    start = len(x) - length
    t = np.arange(length) / length
    pos = start + length / (curve + 1.0) * (1.0 - (1.0 - t) ** (curve + 1.0))
    idx = pos.astype(int)
    frac = (pos - idx)[:, None] if x.ndim == 2 else pos - idx
    y = x.copy()
    y[start:] = x[idx] * (1.0 - frac) + x[np.minimum(idx + 1, len(x) - 1)] * frac
    return fade(y, 0.0, 0.1 * length / SR)


def stutter(x: np.ndarray, piece: int, count: int) -> np.ndarray:
    """x の頭の piece サンプルを count 回くり返す（スタッター）。つなぎ目は短くフェードする。"""
    return np.concatenate([fade(x[:piece], 0.001, 0.003)] * count)


def widen(x: np.ndarray, amount: float, above: float = 300.0) -> np.ndarray:
    """左右の差（サイド成分）のうち above Hz より上を amount 倍にして、ステレオを広げる。

    もとから左右に差がある音にだけ効く。左右が同じ音は、double() か、左右で別の波形にして広げる。
    """
    extra = hp((x[:, 0] - x[:, 1]) / 2.0, above) * (amount - 1.0)
    return x + np.stack([extra, -extra], axis=1)


def double(x: np.ndarray, semis: float = 0.1, late: float = 0.011) -> np.ndarray:
    """モノラルの短い音を、左はそのまま、右はわずかに高くして late 秒遅らせた音にする（2 人で鳴らしたように広がる）。"""
    out = np.zeros((len(x) + int(late * SR), 2))
    add(out[:, 0], x, 0)
    add(out[:, 1], repitch(x, semis), int(late * SR))
    return out


@lru_cache(maxsize=None)
def _reverb_ir(rt60: float, predelay: float, bright: float, lowcut: float, seed: int) -> np.ndarray:
    """減衰するノイズで作る残響のインパルス応答。高域ほど早く減衰させる。"""
    n = int(SR * rt60 * 1.25)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    noise = rng.standard_normal((n, 2))
    low = lp(noise, 2200.0, order=1)
    ir = low * np.exp(-6.908 * t / rt60)[:, None]
    ir += (noise - low) * np.exp(-6.908 * t / (rt60 * bright))[:, None]
    ir *= (1.0 - np.exp(-t / 0.012))[:, None]  # 立ち上がりを柔らかくする
    ir = hp(ir, lowcut)
    ir = fade(ir, fade_out=rt60 * 0.2)
    ir /= np.sqrt((ir**2).sum(axis=0).mean())
    return np.concatenate([np.zeros((int(predelay * SR), 2)), ir])


def reverb(
    x: np.ndarray,
    rt60: float = 2.0,
    predelay: float = 0.02,
    bright: float = 0.5,
    lowcut: float = 250.0,
    seed: int = 1,
) -> np.ndarray:
    """残響成分だけを返す。定常的な入力に対して、音量は入力とほぼ同じになる。

    長さは入力と同じなので、余韻を残したいときは入力の末尾に余白を持たせる。
    """
    ir = _reverb_ir(rt60, predelay, bright, lowcut, seed)
    x = stereo(x)
    wet = np.stack(
        [signal.fftconvolve(x[:, ch], ir[:, ch])[: len(x)] for ch in range(2)], axis=1
    )
    return wet


def delay(
    x: np.ndarray, time: float, feedback: float = 0.4, damp: float = 4000.0, repeats: int = 8
) -> np.ndarray:
    """左右に交互に返るディレイ。エコー成分だけを返す（time は秒）。"""
    x = stereo(x)
    out = np.zeros_like(x)
    step = int(round(time * SR))
    tap = x.mean(axis=1)
    for k in range(1, repeats + 1):
        tap = lp(tap, damp, order=1) * feedback
        start = k * step
        if start >= len(x):
            break
        ch = (k - 1) % 2
        out[start:, ch] += tap[: len(x) - start] * 0.85
        out[start:, 1 - ch] += tap[: len(x) - start] * 0.25
    return out


def pump(n: int, beat: int, kick_beats, depth: float, release: float = 0.6, curve: float = 1.8):
    """キックに合わせて音量を沈めるサイドチェイン風のゲインカーブ。

    kick_beats はキックが鳴る位置（曲頭からの拍数。16 分の位置は 0.25 刻みの小数で渡す）。
    release は元の音量に戻るまでの拍数。
    """
    phase = np.arange(beat) / beat
    shape = 1.0 - depth * (1.0 - np.minimum(1.0, phase / release) ** curve)
    gain = np.ones(n)
    for b in kick_beats:
        start = int(b * beat)
        if start < n:
            end = min(n, start + beat)
            gain[start:end] = shape[: end - start]
    win = np.hanning(193)
    return np.convolve(gain, win / win.sum(), mode="same")  # 拍頭の段差をなくす


@njit(cache=True)
def _release(need, coef):
    out = np.empty(len(need))
    g = 1.0
    for i in range(len(need)):
        g = need[i] if need[i] < g else g + (need[i] - g) * coef
        out[i] = g
    return out


def limiter(x: np.ndarray, gain_db: float, ceiling_db: float, release: float = 0.06) -> np.ndarray:
    """先読みつきのリミッター。Live の Limiter をプレビュー用に近似する。

    Live の Limiter と同じく、抑えるのはサンプルの値。サンプルの間のピーク（トゥルーピーク）は
    シーリングを超えることがあり、Live の録音でも同じだけ超える（手本で +0.2 dBTP）。
    """
    y = x * db(gain_db)
    ceiling = db(ceiling_db)
    look = int(0.0015 * SR)
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(y).max(axis=1), 1e-9))
    ahead = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([need, np.ones(look - 1)]), look
    ).min(axis=1)
    gain = _release(ahead, 1.0 - np.exp(-1.0 / (release * SR)))
    gain = np.convolve(np.concatenate([np.ones(look - 1), gain]), np.ones(look) / look, "valid")
    return y * gain[:, None]


# ---------------------------------------------------------------- サンプル


@lru_cache(maxsize=None)
def load(path: str, trim_db: float | None = -60.0) -> np.ndarray:
    """サンプルを 48 kHz ステレオで読み、前後の無音を落として、ピークを 1.0 に揃える。

    path が packs/ で始まるならこのプロジェクトの素材フォルダから、
    それ以外は Live の Core Library の Samples フォルダから読む。
    尾は、ピークから trim_db を最後に超える所まで残す。録音レベルの低い素材でも、余韻が同じ深さまで残る。
    頭は、ファイルの中で trim_db（dBFS）を初めて超える所から始める。頭だけファイルの中の大きさで見るのは、
    録音レベルの低い素材では打点の手前の雑音がピークの -40 dB を超えることがあり、
    ピークからの大きさで切ると打点が遅れるため。
    trim_db=None なら前後を落とさない。ループは頭の無音も長さのうちなので、None で読む。
    """
    x, sr = sf.read(ROOT / path if path.startswith("packs/") else CORE / path, always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if sr != SR:
        g = np.gcd(SR, sr)
        x = signal.resample_poly(x, SR // g, sr // g, axis=0)
    level = np.abs(x).max(axis=1)
    peak = level.max()
    if trim_db is not None:
        head = int(np.argmax(level > db(trim_db)))
        tail = len(level) - int(np.argmax(level[::-1] > peak * db(trim_db)))
        x = x[head:tail]
    x = x / peak
    x.setflags(write=False)
    return x


_NOTE_NAME = re.compile(r"(?<![A-Za-z])([A-G])(#|b)?(-?\d)(?![0-9A-Za-z#])")
_NOTE_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def named_note(name: str, c4: int = 60) -> int | None:
    """ファイル名の中の音名（C4、G#3、B-1 など）を MIDI ノート番号にする。音名が無ければ None。"""
    m = _NOTE_NAME.search(name)
    if not m:
        return None
    return c4 + _NOTE_STEP[m[1]] + {"#": 1, "b": -1, None: 0}[m[2]] + 12 * (int(m[3]) - 4)


@lru_cache(maxsize=None)
def _note_files(folder: str, match: str, c4: int) -> tuple[tuple[int, str], ...]:
    base = ROOT / folder if folder.startswith("packs/") else CORE / folder
    found = []
    for path in sorted(base.rglob("*")):
        midi = named_note(path.stem, c4)
        if not (path.is_file() and midi is not None and match.lower() in str(path.relative_to(base)).lower()):
            continue
        found.append((midi, f"{folder}/{path.relative_to(base)}"))
    if not found:
        raise FileNotFoundError(f"音名つきのサンプルがありません: {folder}（match={match!r}）")
    return tuple(found)


def sampled(folder: str, midi: float, match: str = "", c4: int = 60) -> np.ndarray:
    """音名つきのサンプルが入ったフォルダから、いちばん近い音を選び、ピッチを合わせて返す。

    folder は load() と同じ書き方。ファイル名の中の C4、G#3、B-1 のような音名を読む。
    match を渡すと、その文字列をフォルダ名かファイル名に含むものだけを使う（"soft"、"vl2" など）。
    大文字と小文字は区別しない。
    c4 は、ファイル名の C4 が指す MIDI ノート番号。Core Library のピアノは C3 が 60 なので 72 を渡す。
    ファイル名どおりの高さで鳴らない素材もある（VCSL の多くは 1 オクターブ高く鳴る）。
    初めて使う素材は `packs.py --pitch` で実際の高さを確かめ、ずれていれば c4 で合わせる。
    サンプルごとの調律のずれは直さない。
    """
    files = _note_files(folder, match, c4)
    note, path = min(files, key=lambda f: (abs(f[0] - midi), f[1]))
    return repitch(load(path), midi - note)


def repitch(x: np.ndarray, semitones: float) -> np.ndarray:
    """再生速度を変えてピッチを動かす（長さも変わる）。"""
    ratio = 2.0 ** (semitones / 12.0)
    pos = np.arange(0, len(x) - 1, ratio)
    idx = pos.astype(int)
    frac = (pos - idx)[:, None] if x.ndim == 2 else pos - idx
    return x[idx] * (1.0 - frac) + x[idx + 1] * frac


def _rubberband(x: np.ndarray, *options: str) -> np.ndarray:
    """外部コマンドの rubberband に x を通す。"""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(src, x, SR, subtype="FLOAT")
        subprocess.run(["rubberband", "--quiet", "--fine", *options, str(src), str(dst)],
                       check=True, capture_output=True)
        y, _ = sf.read(dst, always_2d=x.ndim == 2)
    return y


def stretch(x: np.ndarray, ratio: float) -> np.ndarray:
    """ピッチを変えずに、長さを ratio 倍にする（2.0 で倍の長さ、0.5 で半分）。

    歌や持続音のループをテンポに合わせるときに使う。打楽器のループは reslice() のほうが打点が鈍らない。
    """
    return _rubberband(x, "--time", repr(float(ratio)))


def shift(x: np.ndarray, semitones: float, formant: bool = False) -> np.ndarray:
    """長さを変えずに、ピッチを semitones 半音動かす。

    formant=True にすると声の質（フォルマント）を保つので、歌を上げても子どもの声のようにならない。
    速さごと上げた声がほしいときは repitch() を使う。
    """
    y = _rubberband(x, "--pitch", repr(float(semitones)), *(["--formant"] if formant else []))
    out = np.zeros_like(x)
    out[: len(y)] = y[: len(x)]
    return out


def add(dst: np.ndarray, src: np.ndarray, start: int, gain: float = 1.0) -> None:
    """src を dst の start サンプル目から足し込む。はみ出す分は捨てる。"""
    if start >= len(dst) or start + len(src) <= 0:
        return
    if start < 0:
        src, start = src[-start:], 0
    n = min(len(src), len(dst) - start)
    if dst.ndim == 2 and src.ndim == 1:
        dst[start : start + n] += src[:n, None] * gain
    else:
        dst[start : start + n] += src[:n] * gain


def reslice(loop: np.ndarray, bars: int, bar: int, steps: int = 16) -> np.ndarray:
    """ループを 1 小節 steps 個に等分し、目標のテンポの格子に並べ直す。ピッチは変わらない。

    loop はちょうど bars 小節ぶんの長さに切ってあること。bar は目標の 1 小節のサンプル数（GRID.bar）。
    目標が速ければ各断片の終わりが切れ、遅ければ断片の間に無音ができる。
    打楽器のループ向き。テンポの差が 15 % を超えると不自然になる。
    ループは load(path, trim_db=None) で読み、元のテンポと小節数から計算した長さに切りそろえて渡す。
    """
    count = bars * steps
    src = len(loop) / count
    dst = bar / steps
    out = np.zeros((bars * bar,) + loop.shape[1:])
    for i in range(count):
        piece = loop[int(round(i * src)) : int(round(i * src)) + int(min(src, dst))]
        add(out, fade(piece, 0.001, 0.003), int(round(i * dst)))
    return out
