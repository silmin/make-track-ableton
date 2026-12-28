"""音声ファイルを測って表にする。基準曲と作った曲を同じ物差しで比べるために使う。

    uv run python measure.py benchmarks/<ジャンル> "songs/<曲>/render/<曲名> (preview).wav"

フォルダを渡すと中の音声ファイルをすべて測り、最後に中央値の行を出す。

    長さ    分:秒
    LUFS    曲全体の音量（EBU R128、ゲートあり）
    LRA     音量の変化の幅（LU）。大きいほど静かな場面と大きい場面の差がある
    TP      トゥルーピーク（dBFS）
    BPM     テンポの推定。90〜180 の範囲で表すので、実際は半分や倍のこともある
    キー    調の推定。平行調（C と Am など）を取り違えることがある
    広さ    サイド成分 ÷ ミッド成分（dB）。大きいほどステレオが広い
    sub〜air  20 Hz〜16 kHz のエネルギーに占める各帯域の割合（dB）
              sub 20–60 / bass 60–250 / lowmid 250–1k / mid 1k–4k / high 4k–10k / air 10k–16k Hz
    流れ    曲頭から曲尾までの音量の移り変わり（1 文字が曲の 1/48）

10 分を超えるファイルは、音量と流れ以外を中央の 10 分だけで測る（* を付ける）。

    uv run python measure.py --timeline benchmarks/<ジャンル>

--timeline を付けると、曲ごとに 8 小節単位の展開も出す。展開と音の数を読み取るために使う。

    音量、低、中、高  その区間の大きさ。曲の中でいちばん大きい区間を 0 とした dB
                      低 20–250 Hz / 中 250–4k Hz / 高 4k–16k Hz
    広さ    サイド成分 ÷ ミッド成分（dB）
    打点    1 小節あたりの音の立ち上がりの数。細かく動く音が多いほど大きい
    埋まり  1/3 オクターブ帯域 25 個のうち、いちばん強い帯域から 20 dB 以内にある数。
            多いほど広い音域が鳴っている

音の数そのものは測れない。打点と埋まりはその目安。小節の区切りは推定した BPM で曲頭から
数えるだけなので、実際の小節とずれることがある。10 分を超えるファイルでは出さない。

    uv run python measure.py --detail "benchmarks/<ジャンル>/<曲>.mp3"

--detail を付けると、間の取り方、メロディの刻み、音域、低音の鳴り方も出す。1 曲に 1〜2 分かかる。
拍の位置は低音の立ち上がりから推定し、16 分音符のマスに区切って数える。

    抜き          半拍の音量が、前後 4 小節の中央値より 8 dB 以上落ちた箇所（ブレイクや休符）
    メロディの帯域  500 Hz〜5 kHz の持続音の成分。メロディのほか、コードやアルペジオも含む
      刻み        音の立ち上がりの間隔を 16 分音符の数で数えた割合。短いほど細かく動いている。
                  音符が同じでも、ミックスで数ポイント動く（ある曲でリードだけを ±3 dB すると「1 つ」が 41〜52 %）
      音の長さ    立ち上がってから、次の立ち上がりか無音までの長さ（16 分音符の数）
      鳴っている割合  16 分のマスのうち音があるマスの割合。低いほど休符が多い
      入る位置    立ち上がりが表拍、8 分の裏、16 分の裏のどこにあるか
      高さ        いちばん強い音の高さの推定（中央と、5〜95 % の範囲）
    低音          30〜200 Hz。キックとベースを合わせたもの。刻みと音の長さは、キックとベースの音量の
                  釣り合いで大きく変わる（同じ曲でキックだけを ±3 dB すると「1 つ」が 26〜49 %）。
                  音符の細かさを曲どうしで比べるのには使えない

    uv run python measure.py --pattern "benchmarks/<ジャンル>/<曲>.mp3"

--pattern を付けると、帯域ごとの打点の並びも出す。リズムの組み立て（キック、スネア、ハット、ベースが
1 小節のどこで鳴るか）を読み取るために使う。4 小節ごとに、1 小節を 16 分のマス 16 個に畳み、
各マスの立ち上がりの強さを 8 段階で表す。行ごとに、いちばん強いマスが █ になる。右端はその行の強さの合計。

    低 30–120 Hz       キックとサブ
    中低 150–400 Hz    キックの倍音、スネアの胴
    中高 1.5k–5k Hz    スネアやクラップの打点
    高 7k–11k Hz       ハットとシンバル

小節の頭は、低域の立ち上がりがいちばん強い拍から推定するので、4 拍のうちどこが頭かはずれていることがある。

どれも混ざった音からの推定で、1 つの楽器だけを取り出した値ではない。傾向を見るために使う。
"""

from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import librosa
import numpy as np
from scipy import ndimage, signal

AUDIO = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff"}
BANDS = [("sub", 20, 60), ("bass", 60, 250), ("lowmid", 250, 1000), ("mid", 1000, 4000),
         ("high", 4000, 10000), ("air", 10000, 16000)]
LONG = 600.0  # これより長いファイルは一部だけを測る（秒）
SPARKS = "▁▂▃▄▅▆▇█"
# Krumhansl–Schmuckler の調性プロファイル
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NUMERIC = ["lufs", "lra", "tp", "bpm", "width"] + [name for name, _, _ in BANDS]
THIRDS = 50.0 * 2.0 ** (np.arange(25) / 3.0)  # 1/3 オクターブ帯域の下端（50 Hz〜12.7 kHz）
# 打点の並びを見る帯域（名前, 下端 Hz, 上端 Hz）
PATTERN_BANDS = [("低 30–120 Hz", 30, 120), ("中低 150–400 Hz", 150, 400),
                 ("中高 1.5k–5k Hz", 1500, 5000), ("高 7k–11k Hz", 7000, 11000)]


def decode(path: Path, rate: int, channels: int, start: float | None = None,
           length: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).astype(np.float64)


def ebur128(path: Path) -> tuple[float, float, float]:
    out = subprocess.run(["ffmpeg", "-nostdin", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    summary = out[out.rfind("Summary:"):]

    def value(pattern: str) -> float:
        return float(re.search(pattern, summary).group(1))

    return value(r"I:\s+(-?[\d.]+) LUFS"), value(r"LRA:\s+(-?[\d.]+) LU"), value(r"Peak:\s+(-?[\d.]+) dBFS")


def tempo(y: np.ndarray, rate: int) -> float:
    """音の立ち上がりの自己相関が、拍の 1〜8 倍の間隔で最も強くそろうテンポを探す。"""
    hop = 128
    env = librosa.onset.onset_strength(y=y, sr=rate, hop_length=hop)
    env = env - env.mean()
    acf = signal.fftconvolve(env, env[::-1])[len(env) - 1 :]
    lags = np.arange(len(acf))
    candidates = np.arange(60.0, 200.0, 0.05)
    score = [np.interp(60.0 / bpm * rate / hop * np.arange(1, 9), lags, acf).mean() for bpm in candidates]
    bpm = float(candidates[int(np.argmax(score))])
    while bpm < 90.0:
        bpm *= 2.0
    while bpm >= 180.0:
        bpm /= 2.0
    return bpm


def key(y: np.ndarray, rate: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=rate).mean(axis=1)
    scored = [(np.corrcoef(np.roll(profile, i), chroma)[0, 1], NOTES[i] + suffix)
              for i in range(12) for profile, suffix in ((MAJOR, ""), (MINOR, "m"))]
    return max(scored)[1]


def balance(x: np.ndarray, rate: int) -> dict[str, float]:
    f, p = signal.welch(x.mean(axis=1), rate, nperseg=8192)
    total = p[(f >= 20) & (f < 16000)].sum()
    return {name: 10 * np.log10(p[(f >= lo) & (f < hi)].sum() / total) for name, lo, hi in BANDS}


def width(x: np.ndarray) -> float:
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    return 10 * np.log10(max((side**2).mean(), 1e-20) / max((mid**2).mean(), 1e-20))


def shape(path: Path, columns: int = 48) -> str:
    """曲全体を columns 個に分けた区間ごとの音量を、最大から 24 dB 下までの 8 段階で表す。"""
    x = decode(path, 11025, 1)[:, 0]
    level = np.array([10 * np.log10(max((c**2).mean(), 1e-12)) for c in np.array_split(x, columns)])
    steps = np.clip((level - level.max() + 24.0) / 24.0, 0.0, 1.0) * (len(SPARKS) - 1)
    return "".join(SPARKS[int(round(s))] for s in steps)


def measure(path: Path) -> dict:
    seconds = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout)
    long = seconds > LONG
    window = ((seconds - LONG) / 2, LONG) if long else (None, None)
    lufs, lra, peak = ebur128(path)
    y = decode(path, 22050, 1, *window)[:, 0]
    st = decode(path, 32000, 2, *window)
    return {"name": path.name, "seconds": seconds, "long": long, "lufs": lufs, "lra": lra, "tp": peak,
            "bpm": tempo(y, 22050), "key": key(y, 22050), "width": width(st), **balance(st, 32000),
            "shape": shape(path)}


def timeline(path: Path, bpm: float, bars: int = 8) -> list[str]:
    """曲を bars 小節ごとに区切り、区間ごとの音量、帯域、広さ、打点、埋まりを行にして返す。"""
    rate = 32000
    x = decode(path, rate, 2)
    mono = x.mean(axis=1)
    onsets = librosa.onset.onset_detect(y=mono.astype(np.float32), sr=rate, units="time")
    block = int(round(bars * 4 * 60.0 / bpm * rate))
    rows = []
    for start in range(0, len(mono) - block // 4, block):
        seg, st = mono[start : start + block], x[start : start + block]
        f, p = signal.welch(seg, rate, nperseg=4096)
        levels = [10 * np.log10(max((seg**2).mean(), 1e-12))]
        levels += [10 * np.log10(max(p[(f >= lo) & (f < hi)].sum(), 1e-20))
                   for lo, hi in ((20, 250), (250, 4000), (4000, 16000))]
        thirds = np.array([p[(f >= lo) & (f < lo * 2.0 ** (1 / 3))].sum() for lo in THIRDS])
        filled = int((thirds > thirds.max() * 0.01).sum()) if thirds.max() > 0 else 0
        hits = ((onsets >= start / rate) & (onsets < (start + len(seg)) / rate)).sum()
        rows.append((start / rate, *levels, width(st), hits / (bars * len(seg) / block), filled))
    table = np.array(rows)
    table[:, 1:5] -= table[:, 1:5].max(axis=0)
    out = [f"{right('小節', 9)} {right('時間', 5)} {right('音量', 6)} {right('低', 5)} {right('中', 5)} "
           f"{right('高', 5)} {right('広さ', 6)} {right('打点', 5)} {right('埋まり', 6)}"]
    for i, r in enumerate(table):
        span = f"{i * bars + 1}-{(i + 1) * bars}"
        out.append(f"{span:>9s} {int(r[0] // 60)}:{int(r[0] % 60):02d}  {r[1]:6.1f} {r[2]:5.1f} {r[3]:5.1f} "
                   f"{r[4]:5.1f} {r[5]:6.1f} {r[6]:5.1f} {int(r[7]):6d}")
    return out


def note_name(hz: float) -> str:
    midi = int(round(69 + 12 * np.log2(hz / 440.0)))
    return f"{NOTES[midi % 12]}{midi // 12 - 1}"


def beat_grid(env: np.ndarray, fps: float, bpm: float) -> tuple[float, float]:
    """立ち上がりがいちばん多く乗る拍の格子を探し、(1 拍のフレーム数, 最初の拍の位置) を返す。"""
    frames = np.arange(len(env))
    best = (-1.0, 0.0, 0.0)
    for candidate in np.arange(bpm - 0.3, bpm + 0.3001, 0.02):
        period = 60.0 / candidate * fps
        k = np.arange(int(len(env) / period) - 1)
        for phase in np.arange(0.0, period, 1.0):
            score = np.interp(phase + k * period, frames, env).sum()
            if score > best[0]:
                best = (score, period, phase)
    return best[1], best[2]


def per_slot(energy: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """フレームごとの値を、edges で区切ったマスごとの平均にする。"""
    total = np.concatenate([[0.0], np.cumsum(energy)])
    return (total[edges[1:]] - total[edges[:-1]]) / np.maximum(edges[1:] - edges[:-1], 1)


def activity(slots: np.ndarray) -> np.ndarray:
    """各マスで音が鳴っているか。前後 2 小節の大きいほうの音量から 12 dB 以内なら鳴っているとする。"""
    ref = ndimage.percentile_filter(slots, 90, size=33, mode="nearest")
    return (slots > ref * 10 ** (-12 / 10)) & (ref > slots.max() * 10 ** (-30 / 10))


def shares(counts: list[int], labels: list[str]) -> str:
    total = max(sum(counts), 1)
    return " / ".join(f"{label} {100 * c / total:.0f} %" for label, c in zip(labels, counts))


def rhythm(flux: np.ndarray, slots: np.ndarray, period: float, phase: float) -> list[str]:
    """立ち上がりの強さ flux とマスごとの音量 slots から、刻み、音の長さ、鳴っている割合、入る位置を出す。"""
    active = activity(slots)
    onsets = librosa.onset.onset_detect(onset_envelope=flux, sr=22050, hop_length=256, units="frames")
    q = np.unique(np.round((onsets - phase) / (period / 4)).astype(int))
    q = q[(q >= 0) & (q < len(slots))]
    q = q[active[q]]
    gaps = np.diff(q)
    gaps = gaps[gaps <= 16]
    lengths = []
    for start, nxt in zip(q, np.append(q[1:], len(slots))):
        n = 1
        while start + n < nxt and active[start + n]:
            n += 1
        lengths.append(n)
    lengths = np.array(lengths)
    labels = ["1 つ", "2 つ", "3〜4 つ", "5 つ以上"]

    def spread(v: np.ndarray) -> str:
        return shares([int((v == 1).sum()), int((v == 2).sum()), int(((v >= 3) & (v <= 4)).sum()),
                       int((v >= 5).sum())], labels)

    place = shares([int((q % 4 == 0).sum()), int((q % 4 == 2).sum()), int((q % 2 == 1).sum())],
                   ["表拍", "8 分の裏", "16 分の裏"])
    return [f"    刻み          {spread(gaps)}",
            f"    音の長さ      {spread(lengths)}",
            f"    鳴っている割合  {100 * active.mean():.0f} %",
            f"    入る位置      {place}"]


def pitch_range(y: np.ndarray, rate: int, low: float, high: float, frame: int) -> str:
    f0, voiced, _ = librosa.pyin(y, fmin=low, fmax=high, sr=rate, frame_length=frame, hop_length=frame // 4)
    f0 = f0[voiced & np.isfinite(f0)]
    if len(f0) < 20:
        return "    高さ          推定できなかった"
    lo, mid, hi = np.percentile(f0, [5, 50, 95])
    return (f"    高さ          中央 {note_name(mid)}、5〜95 % は {note_name(lo)}〜{note_name(hi)}"
            f"（{12 * np.log2(hi / lo):.0f} 半音）")


def detail(path: Path, bpm: float) -> list[str]:
    """間の取り方、メロディの帯域と低音の刻み・音域を行にして返す。"""
    rate, hop = 22050, 256
    y = decode(path, rate, 1)[:, 0].astype(np.float32)
    spec = librosa.stft(y, n_fft=2048, hop_length=hop)
    harmonic, _ = librosa.decompose.hpss(spec)
    freqs = librosa.fft_frequencies(sr=rate, n_fft=2048)
    mag = np.abs(spec)
    low, mel = (freqs >= 30) & (freqs < 200), (freqs >= 500) & (freqs < 5000)
    low_flux = np.maximum(np.diff(mag[low].sum(axis=0), prepend=0.0), 0.0)
    period, phase = beat_grid(low_flux, rate / hop, bpm)
    edges = np.round(phase + np.arange(int((mag.shape[1] - phase) / (period / 4))) * period / 4).astype(int)
    slot_time = edges[:-1] * hop / rate

    # 抜き: 半拍ごとの音量が、前後 4 小節の中央値より 8 dB 以上落ちた箇所
    half = per_slot((mag**2).sum(axis=0), edges[::2])
    level = 10 * np.log10(np.maximum(half, 1e-12))
    base = ndimage.median_filter(level, size=65, mode="nearest")
    dropped = (level < base - 8.0) & (base > level.max() - 30.0)
    starts = np.flatnonzero(dropped & ~np.r_[False, dropped[:-1]])
    runs = [int(np.argmin(np.r_[dropped[i:], False])) for i in starts]
    beats = len(half) / 2
    out = [f"  拍の推定 {60.0 * rate / hop / period:.2f} BPM、{beats / 4:.0f} 小節",
           "  抜き  " + (f"{len(starts)} 回（" + shares(
               [sum(r == 1 for r in runs), sum(r == 2 for r in runs), sum(r >= 3 for r in runs)],
               ["半拍", "1 拍", "1 拍半以上"]) + f"）。平均 {beats / 4 / max(len(starts), 1):.0f} 小節に 1 回"
               if len(starts) else "なし")]
    if len(starts):
        times = [slot_time[::2][i] for i in starts[:32]]
        out.append("    位置  " + " ".join(f"{int(t // 60)}:{int(t % 60):02d}" for t in times))

    hmag = np.abs(harmonic[mel])
    out.append("  メロディの帯域（500 Hz〜5 kHz の持続音）")
    out += rhythm(np.maximum(np.diff(hmag, axis=1, prepend=hmag[:, :1]), 0.0).sum(axis=0),
                  per_slot((hmag**2).sum(axis=0), edges), period, phase)
    masked = np.where(mel[:, None], harmonic, 0.0)
    out.append(pitch_range(librosa.istft(masked, hop_length=hop), rate, 220.0, 2100.0, 2048))

    out.append("  低音（30〜200 Hz。キックとベース）")
    out += rhythm(low_flux, per_slot((mag[low] ** 2).sum(axis=0), edges), period, phase)
    bass = signal.resample_poly(signal.sosfiltfilt(signal.butter(6, 200, "lp", fs=rate, output="sos"), y), 1, 5)
    out.append(pitch_range(bass.astype(np.float32), rate // 5, 30.0, 200.0, 1024))
    return out


def pattern(path: Path, bpm: float, bars: int = 4) -> list[str]:
    """帯域ごとの音の立ち上がりを 1 小節 16 マスに畳み、bars 小節ごとの並びを文字で表す。"""
    rate, hop = 22050, 256
    spec = np.abs(librosa.stft(decode(path, rate, 1)[:, 0], n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=rate, n_fft=2048)

    def flux(low: float, high: float) -> np.ndarray:
        band = spec[(freqs >= low) & (freqs < high)].sum(axis=0)
        return np.maximum(np.diff(band, prepend=band[:1]), 0.0)

    period, phase = beat_grid(flux(30, 200), rate / hop, bpm)
    slot = period / 4
    # 小節の頭は、低域の立ち上がりがいちばん強い拍とみなす
    kicks = flux(30, 120)
    beats = int((spec.shape[1] - phase) / period) - 1
    on_beat = np.array([kicks[int(round(phase + k * period))] for k in range(beats)])
    start = phase + int(np.argmax([on_beat[r::4].sum() for r in range(4)])) * period
    count = int((spec.shape[1] - start) / (slot * 16)) - 1
    lines = [f"  打点の並び（{bars} 小節ごと。1 小節を 16 分のマスに畳んだ立ち上がりの強さ）"]
    for name, low, high in PATTERN_BANDS:
        lines.append(f"    {name}")
        rise = flux(low, high)
        for first in range(0, count - bars + 1, bars):
            total = np.zeros(16)
            for bar in range(first, first + bars):
                for step in range(16):
                    at = int(round(start + (bar * 16 + step) * slot))
                    total[step] += rise[max(at - 1, 0) : at + 3].max()
            cells = [(" " + SPARKS)[int(round(v / max(total.max(), 1e-9) * 8))] for v in total]
            seconds = (start + first * 16 * slot) * hop / rate
            lines.append(f"      {first + 1:3d} {int(seconds // 60)}:{seconds % 60:04.1f}  "
                         + "|".join("".join(cells[i : i + 4]) for i in range(0, 16, 4)) + f"  {total.sum():7.0f}")
    return lines


def right(text: str, width: int) -> str:
    """全角文字を 2 桁と数えて右寄せする。"""
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return " " * (width - shown) + text


def row(label: str, m: dict) -> str:
    bands = " ".join(f"{m[name]:6.1f}" for name, _, _ in BANDS)
    return (f"{right(label, 7)} {m['lufs']:6.1f} {m['lra']:5.1f} {m['tp']:+5.1f} {m['bpm']:6.1f} "
            f"{m.get('key', ''):<4s} {m['width']:6.1f} {bands}")


def report(title: str, files: list[Path], with_timeline: bool = False, with_detail: bool = False,
           with_pattern: bool = False) -> None:
    print(f"\n{title}")
    print(f"{right('長さ', 7)} {'LUFS':>6s} {'LRA':>5s} {'TP':>5s} {'BPM':>6s} キー {right('広さ', 6)} "
          + " ".join(f"{name:>6s}" for name, _, _ in BANDS))
    rows = []
    for path in files:
        m = measure(path)
        rows.append(m)
        length = f"{int(m['seconds'] // 60)}:{int(m['seconds'] % 60):02d}" + ("*" if m["long"] else "")
        print(f"{row(length, m)}  {m['name']}")
        print(f"{'':7s} {m['shape']}", flush=True)
        if with_timeline and not m["long"]:
            print("\n".join(timeline(path, m["bpm"])) + "\n", flush=True)
        if with_detail and not m["long"]:
            print("\n".join(detail(path, m["bpm"])) + "\n", flush=True)
        if with_pattern and not m["long"]:
            print("\n".join(pattern(path, m["bpm"])) + "\n", flush=True)
    if len(rows) > 1:
        print(row("中央値", {k: float(np.nanmedian([m[k] for m in rows])) for k in NUMERIC}))


def main(args: list[str]) -> None:
    flags = {a for a in args if a.startswith("--")}
    args = [a for a in args if not a.startswith("--")]
    if not args or flags - {"--timeline", "--detail", "--pattern"}:
        raise SystemExit("usage: uv run python measure.py [--timeline] [--detail] [--pattern] <音声ファイルかフォルダ>...")
    for arg in args:
        path = Path(arg)
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO)
            if not files:
                print(f"\n{path}: 音声ファイルがありません")
                continue
            report(str(path), files, "--timeline" in flags, "--detail" in flags, "--pattern" in flags)
        elif path.is_file():
            report(str(path.parent), [path], "--timeline" in flags, "--detail" in flags, "--pattern" in flags)
        else:
            raise SystemExit(f"見つかりません: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
