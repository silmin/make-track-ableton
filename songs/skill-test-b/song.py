"""「Sugar Wobble」: 147.6 BPM / E♭ メジャーのカワイイ系リディム（ハーフタイム）。

各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。
"""

from __future__ import annotations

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
    pan,
    pump,
    repitch,
    reverb,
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

TITLE = "Sugar Wobble"
GRID = Grid(147.6, bars=32)
LIMITER = (4.1, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (8, 8)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1 の前半

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", 0, 4),
    ("Build", 4, 4),
    ("Drop 1", 8, 8),
    ("Drop 2", 16, 8),
    ("Break", 24, 4),
    ("Drop 3", 28, 4),
    ("End", 32, TAIL),
]

DROPS = bars((8, 24), (28, 32))


class Chord(NamedTuple):
    root: int  # ベースの音（サブは 1 オクターブ下）
    pad: list[int]


# 1 小節ごとに E♭ → Cm → A♭ → B♭ の繰り返し
CHORDS = [
    Chord(39, [58, 63, 67, 70, 75]),
    Chord(36, [60, 63, 67, 72, 75]),
    Chord(44, [60, 63, 68, 72, 75]),
    Chord(46, [58, 62, 65, 70, 74]),
]

# 4 小節のメロディ: (小節, 16 分位置, 16 分での長さ, MIDI ノート)
MELODY = [
    (0, 0, 2, 82), (0, 2, 2, 79), (0, 4, 2, 75), (0, 6, 2, 79), (0, 8, 3, 82), (0, 11, 1, 84),
    (0, 12, 4, 82),
    (1, 0, 2, 84), (1, 2, 2, 82), (1, 4, 2, 79), (1, 6, 2, 75), (1, 8, 4, 77), (1, 12, 2, 79),
    (1, 14, 2, 75),
    (2, 0, 2, 84), (2, 2, 2, 87), (2, 4, 2, 84), (2, 6, 2, 82), (2, 8, 3, 79), (2, 11, 1, 77),
    (2, 12, 4, 79),
    (3, 0, 2, 77), (3, 2, 2, 79), (3, 4, 2, 82), (3, 6, 2, 84), (3, 8, 6, 82), (3, 14, 2, 79),
]

# キックの位置（16 分）。ハーフタイムなので 3 拍目（16 分の 8）はスネア
KICK_PATTERN = [[0, 10], [0, 7, 10]]
KICK_TIMES = [b * 4 + pos / 4 for b in DROPS for pos in KICK_PATTERN[b % 2]]
KICK_TIMES += [b * 4.0 for b in bars((4, 8))]  # ビルドは小節の頭だけ
SNARE_TIMES = [b * 4 + 2.0 for b in DROPS]


def sidechain(depth: float, release: float = 0.6) -> np.ndarray:
    return pump(N, BEAT, sorted(KICK_TIMES + SNARE_TIMES), depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが急降下するサイン波の胴鳴りに、909 のクリックを重ねたキック。"""
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    freq = 50.0 + 130.0 * np.exp(-t / 0.04) + 500.0 * np.exp(-t / 0.006)
    body = saturate(sine(freq, n) * np.exp(-t / 0.11), 1.6)
    body = bell(body, 280.0, -4.0, 0.9)
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 900.0)
    hit = body.copy()
    add(hit, click, 0, 0.6)
    hit = fade(hp(hit, 28.0), 0.0003, 0.05)
    out = np.zeros(N)
    for b in KICK_TIMES:
        add(out, hit, int(b * BEAT), db(-2.0) if b < 32 else 1.0)
    return stereo(out)


def snare() -> np.ndarray:
    """ハーフタイムの 3 拍目のスネアと、ビルドのロール。"""
    c = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.30 * SR)], 0, 0.08)
    s = fade(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.30 * SR)], 0, 0.1)
    hit = s.copy()
    add(hit, c, 0, 0.7)
    out = np.zeros((N, 2))
    for t in SNARE_TIMES:
        add(out, hit, int(t * BEAT))
    for b in bars((24, 28)):  # ブレイクは軽く手拍子だけ
        add(out, c, b * BAR + 2 * BEAT, 0.35)
    # ビルド: 4 分 → 8 分 → 16 分 → 32 分と細かくしながら上げる
    for bar, div in zip(range(4, 8), (4, 8, 16, 32)):
        count = div if bar < 7 else div * 3 // 4
        for i in range(count):
            pos = (bar - 4) * 16 + i * 16 / div
            prog = pos / 64.0
            add(out, repitch(s, 4.0 * prog**2), bar * BAR + int(pos * S16), 0.25 + 0.6 * prog**1.5)
    wet = reverb(out, rt60=1.1, predelay=0.012, bright=0.6, lowcut=500.0, seed=11)
    return hp(out + wet * db(-11), 160.0)


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.06 * SR)], 0, 0.03)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.18 * SR)], 0, 0.07)
    loop = np.zeros((2 * BAR, 2))
    for i in range(32):
        if i % 2 == 0:
            add(loop, pan(mono(closed), 0.2), i * S16, [0.6, 0.35][(i // 2) % 2] * rng.uniform(0.85, 1.1))
        elif i % 8 == 7:
            add(loop, pan(mono(closed), -0.2), i * S16, 0.25 * rng.uniform(0.85, 1.1))
        if i % 8 == 4:
            add(loop, pan(mono(opened), -0.15), i * S16, 0.45 * rng.uniform(0.92, 1.05))
    out = place(split(loop), bars((2, 8), (8, 24), (28, 32)))
    out[7 * BAR + 2 * BEAT : 8 * BAR] = 0.0  # ドロップ前の 2 拍は空ける
    out = shelf(hp(out, 500.0), 9000.0, 3.0)
    return shelf(out, 10000.0, 4.0)  # 基準に合わせて air を足す


# ================================================================ ベース


def riddim_note(freq: float, gate_n: int, wobble: float) -> np.ndarray:
    """矩形波とノコギリ波を、LFO で揺らしたレゾナンスの強いフィルターに通して歪ませる。"""
    n = gate_n + int(0.02 * SR)
    t = np.arange(n) / SR
    x = square(freq, n, 0.0, 0.4) * 0.6 + saw(freq, n) * 0.5 + saw(freq * 1.006, n, 0.3) * 0.35
    lfo = 0.5 - 0.5 * np.cos(2 * np.pi * wobble * t)  # 音の頭は閉じた状態から始める
    x = svf(x, 160.0 + 2600.0 * lfo**1.5, q=3.5, poles=2)
    x = saturate(x * 1.5, 3.0)
    return x * adsr(n, gate_n, 0.002, 0.3, 0.9, 0.012)


# リディムの 1 小節: (16 分位置, 16 分での長さ, 1 拍あたりの揺れの回数)
RIDDIM = [(0, 3, 3.0), (3, 3, 3.0), (6, 2, 2.0), (10, 2, 4.0), (12, 4, 1.5)]
RIDDIM_FILL = [(0, 3, 3.0), (3, 3, 3.0), (6, 2, 2.0), (8, 2, 4.0), (10, 2, 4.0), (12, 4, 6.0)]


def bass() -> np.ndarray:
    """サブ（サイン波）とリディムの中域ベースを 1 パートにまとめる。"""
    rate = GRID.bpm / 60.0
    segs = [[np.zeros(BAR + int(0.05 * SR)) for _ in range(4)] for _ in range(2)]
    subs = [np.zeros(BAR + int(0.05 * SR)) for _ in range(4)]
    for b, chord in enumerate(CHORDS):
        f = midi_hz(chord.root)
        for k, pattern in enumerate((RIDDIM, RIDDIM_FILL)):
            for pos, length, wob in pattern:
                gate = int(length * S16 * 0.92)
                add(segs[k][b], riddim_note(f, gate, wob * rate), pos * S16)
        for pos, length, _ in RIDDIM:
            gate = int(length * S16 * 0.95)
            # 音の頭で位相を 0 から始める
            add(subs[b], fade(sine(f / 2.0, gate), 0.003, 0.01), pos * S16)
    mid = place(segs[0], [b for b in DROPS if b % 4 != 3]) + place(segs[1], [b for b in DROPS if b % 4 == 3])
    mid = hp(mid, 110.0)
    low = lp(place(subs, DROPS), 120.0)
    out = mid * db(-3) + low
    return out * sidechain(0.5, 0.25)


# ================================================================ 上モノ


def chords() -> np.ndarray:
    """スーパーソウの和音。ドロップではキックとスネアでうねらせる。"""
    rng = np.random.default_rng(5)
    n = BAR + int(0.25 * SR)
    env = adsr(n, BAR - int(0.02 * SR), 0.01, 0.4, 0.8, 0.08)[:, None]
    segments = []
    for chord in CHORDS:
        seg = np.zeros((n, 2))
        for m in chord.pad:
            f = midi_hz(m)
            x = supersaw(f, n, rng, 22.0, 1.0) * 0.4
            # 左右それぞれに別のデチューンの層を置いて広がりを出す
            x[:, 0] += supersaw(f, n, rng, 26.0, 0.0)[:, 0] * 0.8
            x[:, 1] += supersaw(f, n, rng, 19.0, 0.0)[:, 1] * 0.8
            x += stereo(sine(f * 2.0, n)) * 0.25  # 高いきらめき
            seg += x * env
        segments.append(seg)
    out = place(segments, bars((0, BARS)))
    # 最後の E♭ を伸ばす
    n_end = 3 * BAR
    last = np.zeros((n_end, 2))
    for m in CHORDS[0].pad:
        last += supersaw(midi_hz(m), n_end, rng, 22.0, 1.0)
    add(out, last * adsr(n_end, int(1.5 * BAR), 0.01, 0.6, 0.7, 1.2)[:, None], BARS * BAR)
    cutoff = automate([(0, 900), (4, 1500), (7.75, 6000), (8, 12000), (24, 12000), (24.01, 2500),
                       (27.75, 7000), (28, 12000), (32, 12000), (36, 3000)], log=True)
    level = automate([(0, 0.7), (4, 0.8), (8, 1.0), (24, 1.0), (24.01, 0.85), (28, 0.85),
                      (28.01, 1.0), (36, 1.0)])
    out = svf(out, cutoff, q=0.8, poles=2) * level[:, None]
    for b in (7, 27):  # ドロップ直前の 1 拍は空ける
        out[b * BAR + 3 * BEAT : (b + 1) * BAR] *= np.linspace(1, 0, BEAT)[:, None] ** 4
    out = hp(out, 200.0)
    out = out * sidechain(0.8, 0.5)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.55, lowcut=400.0, seed=21)
    return shelf(out + wet * db(-12), 10000.0, 4.0)  # 基準に合わせて air を足す


def lead_note(freq: float, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    """細い矩形波にオクターブ上のサイン波を足した、かわいいベル寄りのリード。"""
    n = gate_n + int(0.3 * SR)
    t = np.arange(n) / SR
    x = square(freq, n, 0.0, 0.25) * 0.6 + sine(freq * 2.0, n) * 0.35 * np.exp(-t / 0.15)
    x = svf(x, 3000.0 + 7000.0 * np.exp(-t / 0.08), q=0.9)
    x = x * adsr(n, gate_n, 0.003, 0.15, 0.6, 0.08)
    return pan(x, rng.uniform(-0.3, 0.3))


def lead() -> np.ndarray:
    rng = np.random.default_rng(7)
    segments = [np.zeros((BAR + SR, 2)) for _ in range(4)]
    for b, pos, length, m in MELODY:
        add(segments[b], lead_note(midi_hz(m), int(length * S16 * 0.9), rng), pos * S16)
    out = place(segments, bars((0, 7), (8, 24), (24, 32)))
    level = automate([(0, 0.6), (4, 0.7), (7.9, 0.7), (8, 1.0), (24, 1.0), (24.01, 0.8), (28, 0.8),
                      (28.01, 1.0), (36, 1.0)])
    out = hp(out * level[:, None], 300.0)
    out = out * sidechain(0.35, 0.5)
    out = out + delay(out, 3 * S16 / SR, 0.4, 6000.0) * db(-10)
    wet = reverb(out, rt60=2.4, predelay=0.03, bright=0.55, lowcut=400.0, seed=22)
    out = shelf(out + wet * db(-11), 8000.0, 2.0)
    return shelf(out, 10000.0, 4.0)  # 基準に合わせて air を足す


# ================================================================ ミックス


DROP = (8, 16)

TRACKS = [
    Part("Kick", kick, -15.5, DROP, 14, 2),
    Part("Snare", snare, -35.5, DROP, 15, 4),
    Part("Hats", hats, -24.5, DROP, 17, 2),
    Part("Bass", bass, -17.0, DROP, 9, 4),
    Part("Chords", chords, -19.0, DROP, 24, 4),
    Part("Lead", lead, -17.5, DROP, 12, 4),
]
