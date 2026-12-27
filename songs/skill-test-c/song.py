"""「Glockenspiel Tram」: 159 BPM / G マイナーのかわいいベースミュージック。

メロディはグロッケンシュピール（VCSL）。鳥の声（夜明けの録音）を薄く重ねる。
各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from arrange import Grid, Part, bars
from dsp import (
    SR,
    add,
    adsr,
    bell,
    db,
    delay,
    fade,
    hp,
    load,
    lp,
    midi_hz,
    mono,
    noise,
    pan,
    pump,
    repitch,
    reverb,
    sampled,
    saturate,
    saw,
    shelf,
    sine,
    soft_clip,
    square,
    stereo,
    supersaw,
    svf,
)

TITLE = "Glockenspiel Tram"
GRID = Grid(159, bars=32)
LIMITER = (6.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (20, 8)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 2

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", 0, 4),
    ("Intro Groove", 4, 4),
    ("Drop 1", 8, 8),
    ("Break", 16, 4),
    ("Drop 2", 20, 8),
    ("Outro", 28, 4),
    ("End", 32, TAIL),
]


class Chord(NamedTuple):
    sub: int  # サブベース
    bass: int  # 中域ベース
    pad: list[int]  # 和音の 4 音
    arp: list[int]  # プラックのアルペジオ


# コード進行は 1 小節ごとに Gm → E♭ → B♭ → F の繰り返し
CHORDS = [
    Chord(31, 43, [62, 67, 70, 74], [67, 70, 74, 79]),
    Chord(27, 39, [63, 67, 70, 75], [67, 70, 75, 79]),
    Chord(34, 46, [62, 65, 70, 74], [65, 70, 74, 77]),
    Chord(29, 41, [60, 65, 69, 72], [65, 69, 72, 77]),
]

# 8 小節のメロディ: (小節, 16 分位置, 16 分での長さ, MIDI ノート)。
# 16 分で高さを変えながら転がし、各小節の 6〜7 と最後の小節の後半を休符にする
MELODY = [
    (0, 0, 1, 86), (0, 1, 1, 82), (0, 2, 1, 79), (0, 3, 1, 82), (0, 4, 1, 86), (0, 5, 1, 84), (0, 8, 1, 84),
    (0, 9, 1, 86), (0, 10, 1, 82), (0, 11, 1, 81), (0, 12, 1, 79), (0, 13, 1, 81), (0, 14, 2, 82),
    (1, 0, 1, 91), (1, 1, 1, 87), (1, 2, 1, 82), (1, 3, 1, 87), (1, 4, 1, 91), (1, 5, 1, 89),
    (1, 8, 1, 89), (1, 9, 1, 87), (1, 10, 1, 86), (1, 11, 1, 87), (1, 12, 3, 82),
    (2, 0, 1, 89), (2, 1, 1, 86), (2, 2, 1, 82), (2, 3, 1, 86), (2, 4, 1, 89), (2, 5, 1, 87), (2, 8, 1, 86),
    (2, 9, 1, 87), (2, 10, 1, 89), (2, 11, 1, 87), (2, 12, 1, 91), (2, 13, 1, 89), (2, 14, 2, 86),
    (3, 0, 2, 84), (3, 2, 1, 81), (3, 3, 1, 84), (3, 4, 1, 89), (3, 5, 1, 87),
    (3, 8, 1, 87), (3, 9, 1, 86), (3, 10, 1, 84), (3, 11, 1, 82),
    (4, 0, 1, 86), (4, 1, 1, 82), (4, 2, 1, 79), (4, 3, 1, 82), (4, 4, 1, 86), (4, 5, 1, 84), (4, 8, 1, 84),
    (4, 9, 1, 86), (4, 10, 1, 82), (4, 11, 1, 81), (4, 12, 1, 79), (4, 13, 1, 81), (4, 14, 2, 82),
    (5, 0, 1, 91), (5, 1, 1, 87), (5, 2, 1, 82), (5, 3, 1, 87), (5, 4, 1, 91), (5, 5, 1, 89),
    (5, 8, 1, 89), (5, 9, 1, 87), (5, 10, 1, 86), (5, 11, 1, 87), (5, 12, 3, 82),
    (6, 0, 1, 89), (6, 1, 1, 86), (6, 2, 1, 82), (6, 3, 1, 86), (6, 4, 1, 89), (6, 5, 1, 87), (6, 8, 1, 91),
    (6, 9, 1, 93), (6, 10, 1, 94), (6, 11, 1, 93), (6, 12, 1, 94), (6, 13, 1, 91), (6, 14, 2, 89),
    (7, 0, 1, 84), (7, 1, 1, 86), (7, 2, 1, 87), (7, 3, 1, 89),
    (7, 4, 1, 91), (7, 5, 1, 89), (7, 8, 4, 93),
]

# ドロップ 2 の最後の小節だけ、裏拍から跳ねて締める
MELODY_CLIMAX = [(7, 0, 1, 89), (7, 1, 1, 91), (7, 3, 2, 94), (7, 6, 2, 93), (7, 10, 4, 98)]

# キックの 16 分位置（ハーフタイム寄り）。拍 3 にクラップ
KICK_POS = [0, 6, 10]
KICK_BARS = bars((0, 16), (20, 32))
KICK_HITS = [b * 16 + p for b in KICK_BARS for p in KICK_POS] + [b * 16 + 14 for b in (3, 7, 11, 23, 27)]
KICK_HITS = sorted(set(KICK_HITS) - {15 * 16 + 10})  # ブレイク直前は空ける


KICK_BEATS = [h / 4 for h in KICK_HITS]  # pump() に渡す拍の位置


def sidechain(depth: float, release: float = 0.6) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    freq = 50.0 + 140.0 * np.exp(-t / 0.035) + 600.0 * np.exp(-t / 0.005)
    body = saturate(sine(freq, n) * np.exp(-t / 0.11), 1.6)
    body = bell(body, 300.0, -4.0, 0.9)
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 1000.0)
    hit = body.copy()
    add(hit, click, 0, 0.5)
    hit = fade(hp(hit, 30.0), 0.0003, 0.04)
    out = np.zeros(N)
    for h in KICK_HITS:
        bar = h // 16
        level = db(-2.0) if bar < 4 or bar >= 28 else 1.0
        add(out, hit, h * S16, level)
    return stereo(out)


def clap() -> np.ndarray:
    c = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.3 * SR)], 0, 0.08)
    s = fade(hp(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.22 * SR)], 250.0), 0, 0.07)
    hit = c.copy()
    add(hit, s, 0, 0.4)
    out = np.zeros((N, 2))
    for b in bars((4, 16), (20, 32)):
        add(out, hit, b * BAR + 2 * BEAT)
    wet = reverb(out, rt60=0.8, predelay=0.01, bright=0.6, lowcut=500.0, seed=11)
    return hp(out + wet * db(-10), 200.0)


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.05 * SR)], 0, 0.02)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.16 * SR)], 0, 0.06)
    loop_c = np.zeros((4 * BAR, 2))
    loop_o = np.zeros((4 * BAR, 2))
    velocity = [0.55, 0.25, 0.0, 0.32]
    for i in range(64):
        v = velocity[i % 4] * rng.uniform(0.85, 1.1)
        if v > 0:
            add(loop_c, closed, i * S16 + int(rng.uniform(0, 0.0015) * SR), v)
        if i % 4 == 2:
            add(loop_o, opened, i * S16, 0.7 * rng.uniform(0.92, 1.05))
    out = place(split(pan(mono(loop_c), 0.35)), bars((0, 16), (18, 32)))
    out += place(split(pan(mono(loop_o), -0.35)), bars((4, 16), (20, 28)))
    out[15 * BAR + 2 * BEAT : 16 * BAR] = 0.0
    level = automate([(0, 0.7), (4, 0.7), (4.01, 1.0), (16, 1.0), (18, 0.5), (20, 1.0), (28, 1.0),
                      (32, 0.5), (36, 0.5)])
    out = shelf(hp(out, 600.0), 9000.0, 2.5)
    out = shelf(out, 10000.0, 4.0)  # 帯域合わせ: air
    return out * level[:, None]


def tops() -> np.ndarray:
    """シェイカーの 16 分。ドロップだけ。"""
    rng = np.random.default_rng(3)
    shaker = load("One Shots/Drums/Shaker/Shaker 808 Reviv.wav")
    loop = np.zeros((4 * BAR, 2))
    for i in range(64):
        add(loop, shaker, i * S16 + int(rng.uniform(0, 0.002) * SR),
            [0.9, 0.4, 0.7, 0.45][i % 4] * rng.uniform(0.85, 1.1))
    out = place(split(pan(mono(loop), 0.3)), bars((8, 16), (20, 28)))
    out = shelf(hp(out, 900.0), 9000.0, 2.0)
    return shelf(out, 10000.0, 4.0)  # 帯域合わせ: air


def perc() -> np.ndarray:
    """ウッドブロックとクラベスのコロコロした合いの手。"""
    rng = np.random.default_rng(4)
    wood = fade(load("packs/vcsl/Idiophones/Struck Idiophones/Woodblock/wood_click_pp_rr1.wav")
                [: int(0.15 * SR)], 0, 0.05)
    wood2 = repitch(wood, 5.0)
    clave = fade(load("packs/vcsl/Idiophones/Struck Idiophones/Claves/Legacy/claves_mf.wav")
                 [: int(0.15 * SR)], 0, 0.05)
    loop = np.zeros((2 * BAR, 2))
    for pos, hit, p, v in ((3, wood, -0.5, 0.7), (7, wood2, 0.5, 0.6), (11, wood, -0.5, 0.55),
                           (12, clave, 0.3, 0.5), (19, wood, -0.5, 0.7), (23, wood2, 0.5, 0.6),
                           (27, clave, 0.3, 0.5), (29, wood2, 0.5, 0.5), (30, wood, -0.5, 0.6)):
        add(loop, pan(mono(hit), p), pos * S16, v * rng.uniform(0.9, 1.05))
    out = place(split(loop), bars((4, 16), (20, 32)))
    wet = reverb(out, rt60=0.7, predelay=0.01, bright=0.6, lowcut=500.0, seed=14)
    return hp(out + wet * db(-12), 300.0)


def fills() -> np.ndarray:
    """ブレイク後半のスネアロールと、フレーズ終わりのフィル。"""
    snare = fade(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.2 * SR)], 0, 0.07)
    tom_hi = fade(load("One Shots/Drums/Tom/Tom 909 Hi.aif")[: int(0.25 * SR)], 0, 0.08)
    tom_mid = fade(load("One Shots/Drums/Tom/Tom 909 Mid.aif")[: int(0.3 * SR)], 0, 0.1)
    out = np.zeros((N, 2))
    # 小節 18〜20: 8 分 → 16 分 → 32 分と細かくしながら上げる
    steps = []
    for bar, div in enumerate([8, 16]):
        steps += [bar * 16 + i * 16 / div for i in range(div)]
    for pos in steps:
        prog = pos / 32.0
        add(out, repitch(snare, 7.0 * prog**2), 18 * BAR + int(pos * S16), 0.3 + 0.7 * prog**1.5)
    for bar in (7, 23):
        for pos, v in ((12, 0.5), (13, 0.6), (14, 0.75), (15, 0.9)):
            add(out, snare, bar * BAR + pos * S16, v)
    for bar in (11, 27):
        for pos, tom, p in ((12, tom_hi, -0.3), (13, tom_hi, -0.3), (14, tom_mid, 0.3), (15, tom_mid, 0.3)):
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.55)
    wet = reverb(out, rt60=1.2, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 180.0)


# ================================================================ ベース


def sub() -> np.ndarray:
    x = np.zeros(N)
    for b in range(BARS + TAIL):  # 小節ごとに位相を 0 から始める
        x[b * BAR : (b + 1) * BAR] = fade(sine(midi_hz(CHORDS[b % 4].sub), BAR), 0.004, 0.004)
    x = saturate(x * 0.9, 1.4)
    level = automate([(0, 0.8), (8, 0.8), (8.01, 1.0), (16, 1.0), (16.01, 0.55), (20, 0.55),
                      (20.01, 1.0), (28, 1.0), (28.01, 0.8), (32, 0.8), (32.05, 0), (36, 0)])
    x = hp(lp(x * level, 170.0), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.95, release=0.5, curve=1.6)
    return stereo(x)


def bass() -> np.ndarray:
    """16 分で跳ねる、矩形波寄りの丸い中域ベース。オクターブ上に跳ねて転がす。"""

    def note(freq: float, gate_n: int, vel: float) -> np.ndarray:
        n = gate_n + int(0.05 * SR)
        t = np.arange(n) / SR
        x = square(freq, n, 0.0, 0.35) * 0.8 + saw(freq, n, 0.2) * 0.3
        x = svf(x, 260.0 + 2200.0 * vel * np.exp(-t / 0.06), q=1.5, poles=4)
        return x * adsr(n, gate_n, 0.002, 0.1, 0.55, 0.03) * vel

    # (16 分位置, 長さ, オクターブ, 強さ)
    pattern = [(0, 2, 1, 1.0), (3, 1, 2, 0.7), (6, 2, 1, 0.95), (8, 1, 2, 0.6), (10, 2, 1, 0.95),
               (12, 1, 2, 0.65), (13, 1, 1, 0.6), (14, 2, 2, 0.8)]
    segs = []
    for c in CHORDS:
        seg = np.zeros(BAR + 2 * S16)
        f = midi_hz(c.bass)
        for pos, length, octv, v in pattern:
            add(seg, note(f * octv, int(length * S16 * 0.85), v), pos * S16)
        segs.append(seg)
    out = place(segs, bars((4, 16), (20, 32)))
    cutoff = automate([(0, 900), (4, 900), (8, 5000), (16, 5000), (20, 6000), (28, 6000),
                       (32, 1000), (36, 1000)], log=True)
    out = svf(out, cutoff, q=0.8)
    out = saturate(hp(out, 100.0), 1.5)
    return out * sidechain(0.65, 0.4)


# ================================================================ 上モノ


def chords() -> np.ndarray:
    """フューチャーベース風のスーパーソウの刻み。"""
    rng = np.random.default_rng(5)
    stabs = [(0, 1), (1, 1), (3, 1), (6, 2), (10, 1), (11, 1), (12, 1), (14, 2)]  # (16 分位置, 長さ)
    segs = []
    for chord in CHORDS:
        seg = np.zeros((BAR + int(0.2 * SR), 2))
        for pos, length in stabs:
            n = length * S16 + int(0.12 * SR)
            env = adsr(n, int(length * S16 * 0.8), 0.003, 0.12, 0.6, 0.05)[:, None]
            for m in chord.pad + [chord.pad[1] + 12]:
                f = midi_hz(m)
                x = np.zeros((n, 2))  # 左右で別のスーパーソウにして広げる
                x[:, 0] += supersaw(f, n, rng, 26.0, 0.0)[:, 0]
                x[:, 1] += supersaw(f, n, rng, 19.0, 0.0)[:, 1]
                add(seg, x * env, pos * S16)
        segs.append(seg)
    out = place(segs, bars((8, 16), (18, 28)))
    cutoff = automate([(0, 8000), (16, 8000), (18, 600), (20, 4000), (20.01, 9000), (28, 9000),
                       (36, 9000)], log=True)
    out = svf(out, cutoff, q=0.8, poles=2)
    out = hp(out, 180.0) * sidechain(0.7, 0.5)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return out + wet * db(-12)


GLOCK = "packs/vcsl/Idiophones/Struck Idiophones/Glockenspiel"
GLOCK_TUNE = -0.15  # VCSL のグロッケンは全体に 10〜20 セント高い


@lru_cache(maxsize=None)
def glock_hit(m: int) -> np.ndarray:
    x = sampled(GLOCK, m, match="medium", c4=72)
    return repitch(x, GLOCK_TUNE)


def glock_note(m: int, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    """グロッケンの 1 音。音の長さのあと 0.2 秒で消して、短く刻む。"""
    x = glock_hit(m)[: gate_n + int(0.2 * SR)]
    return pan(mono(fade(x, 0, 0.2)), rng.uniform(-0.8, 0.8)) * rng.uniform(0.88, 1.0)


def melody(transpose: int = 0, seed: int = 7, climax: bool = False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    segments = [np.zeros((BAR + SR, 2)) for _ in range(8)]
    notes = [n for n in MELODY if n[0] != 7] + MELODY_CLIMAX if climax else MELODY
    for b, pos, length, m in notes:
        add(segments[b], glock_note(m + transpose, int(length * S16), rng), pos * S16)
    return segments


def glock() -> np.ndarray:
    out = place(melody(), bars((8, 16)))
    out += place(melody(-12, seed=8), bars((16, 20))) * 0.8  # ブレイクは 1 オクターブ下で
    out += place(melody(), bars((20, 27)))
    out += place(melody(climax=True), bars((27, 28)))
    out += place(melody(12, seed=9), bars((24, 28))) * 0.3
    # イントロ後半は最初の 2 小節だけをちらっと出す
    out += place(melody(seed=10), [4, 5]) * 0.5
    out = hp(out, 400.0)
    out = out * sidechain(0.3, 0.5)
    out = out + delay(out, 3 * S16 / SR, 0.35, 6000.0) * db(-13)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.55, lowcut=500.0, seed=22)
    return shelf(out + wet * db(-13), 10000.0, 4.0)  # 帯域合わせ: air


def pluck_note(freq: float, vel: float) -> np.ndarray:
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    x = square(freq, n, 0.0, 0.25) + saw(freq * 1.005, n, 0.37) * 0.5
    x = svf(x, 400.0 + 5000.0 * vel * np.exp(-t / 0.04), q=1.4, poles=4)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.08) * vel


def pluck() -> np.ndarray:
    """8 分のアルペジオ。左右で別の並びにして広げる。"""
    order_l = [0, 2, 1, 3, 2, 1, 3, 2]
    order_r = [1, 3, 2, 0, 3, 2, 0, 1]
    segs = []
    for chord in CHORDS:
        seg = np.zeros((BAR + int(0.3 * SR), 2))
        for i in range(8):
            v = 1.0 if i % 2 == 0 else 0.7
            add(seg, pan(pluck_note(midi_hz(chord.arp[order_l[i]] + 12), v), -0.9), i * 2 * S16)
            add(seg, pan(pluck_note(midi_hz(chord.arp[order_r[i]] + 12), v * 0.9), 0.9), i * 2 * S16 + S16)
        segs.append(seg)
    out = place(segs, bars((4, 8), (12, 16), (20, 28)))
    level = automate([(0, 0.6), (8, 0.6), (8.01, 1.0), (36, 1.0)])
    out = hp(out, 300.0) * level[:, None] * sidechain(0.4, 0.5)
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.5, lowcut=400.0, seed=23)
    return out + wet * db(-12)


def pad_chord(notes: list[int], n: int, env: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += x * env[:, None]
    return out


def pad() -> np.ndarray:
    rng = np.random.default_rng(13)
    n = BAR + int(0.8 * SR)
    env = adsr(n, BAR, 0.2, 1.0, 0.9, 0.4)
    out = place([pad_chord(c.pad, n, env, rng) for c in CHORDS], bars((0, 8), (16, 20), (28, 32)))
    n = 3 * BAR  # 最後の Gm を伸ばす
    add(out, pad_chord(CHORDS[0].pad, n, adsr(n, int(1.5 * BAR), 0.2, 1.0, 0.9, 1.2), rng), BARS * BAR)
    cutoff = automate([(0, 900), (8, 2200), (16, 1600), (20, 2600), (28, 2000), (36, 700)], log=True)
    out = svf(out, cutoff, q=0.8, poles=4)
    out = hp(out, 200.0) * sidechain(0.5, 0.6)
    wet = reverb(out, rt60=3.5, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


def birds() -> np.ndarray:
    """夜明けの鳥の声（Glencairnie の録音、CC BY 4.0）。低い風の音を落として薄く敷く。"""
    src = load("packs/field-recordings/Dawn chorus at Glencairnie big bungalow Craigmore DM.ogg",
               trim_db=None)
    x = src[110 * SR : 110 * SR + N]
    x = hp(x, 1800.0, order=4)
    level = automate([(0, 1.0), (8, 1.0), (8.5, 0.5), (16, 0.5), (16.5, 1.0), (20, 1.0), (20.5, 0.5),
                      (28, 0.5), (28.5, 1.0), (36, 1.0)])
    return fade(x * level[:, None], 1.0, 0.0)


# ================================================================ FX


def riser() -> np.ndarray:
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 300.0 * (40.0**p), q=2.5, mode="bp") * 2.0
        x += svf(noise(n, seed + 1), 500.0 * (25.0**p), q=0.8, mode="hp") * 0.25 * p[:, None]
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0, 0.01), int(end_bar * BAR) - n)

    up(8, 2, 0.7, 30)
    up(19.75, 3.75, 1.0, 32)
    up(28, 1, 0.5, 34)
    out = hp(out, 250.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return out + wet * db(-9)


def impact() -> np.ndarray:
    crash = load("One Shots/Drums/Cymbal/Crash 909.aif")
    out = np.zeros((N, 2))
    for b, lv in ((8, 0.8), (16, 0.6), (20, 1.0), (28, 0.6)):
        add(out, hp(crash, 400.0), b * BAR, lv * 0.6)
    wet = reverb(out, rt60=2.5, predelay=0.0, bright=0.55, lowcut=400.0, seed=29)
    out = out + wet * db(-9)
    n = BAR  # 逆再生のクラッシュでセクションの頭へ向かう
    src = np.zeros((n, 2))
    add(src, hp(crash, 500.0), 0)
    src = src + reverb(src, rt60=2.0, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.4
    for b in (8, 20):
        add(out, rev, b * BAR - n)
    return out


# ================================================================ ミックス


DROP = (20, 28)
BREAK = (16, 20)

TRACKS = [
    Part("Kick", kick, -15.0, DROP, 14, 4),
    Part("Clap", clap, -35.5, DROP, 15, 4),
    Part("Hats", hats, -24.5, DROP, 17, 4),
    Part("Tops", tops, -29.0, DROP, 16, 4),
    Part("Perc", perc, -32.0, DROP, 13, 2),
    Part("Fills", fills, -23.0, (18, 20), 28, 4),
    Part("Sub", sub, -19.5, DROP, 9, 4),
    Part("Bass", bass, -20.5, DROP, 22, 4),
    Part("Chords", chords, -18.0, DROP, 24, 4),
    Part("Glock", glock, -19.5, DROP, 12, 8),
    Part("Pluck", pluck, -19.5, DROP, 21, 4),
    Part("Pad", pad, -25.0, BREAK, 19, 4),
    Part("Birds", birds, -36.0, (0, 8), 3, 4),
    Part("Riser", riser, -25.0, (18, 20), 41, 4),
    Part("Impact", impact, -33.0, DROP, 27, 4),
]
