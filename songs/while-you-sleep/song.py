"""「While You Sleep」: 128 BPM / A マイナーのプログレッシブハウス。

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
    noise,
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

TITLE = "While You Sleep"
GRID = Grid(128, bars=104)
LIMITER = (4.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (32, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", 0, 8),
    ("Intro Groove", 8, 8),
    ("Breakdown 1", 16, 8),
    ("Build 1", 24, 8),
    ("Drop 1", 32, 16),
    ("Groove", 48, 8),
    ("Breakdown 2", 56, 8),
    ("Build 2", 64, 8),
    ("Drop 2", 72, 16),
    ("Drop 2 Out", 88, 8),
    ("Outro", 96, 8),
    ("End", 104, TAIL),
]


class Chord(NamedTuple):
    sub: int  # サブベース
    bass: int  # 中域ベース
    pad: list[int]  # 和音の中心になる 4 音
    top: list[int]  # スーパーソウで上に重ねる音
    arp: list[int]  # プラックのアルペジオ
    choir: list[int]


# コード進行は 1 小節ごとに Am → F → C → G の繰り返し
CHORDS = [
    Chord(33, 45, [57, 60, 64, 67], [72, 76], [69, 72, 76, 81], [69, 72, 76]),
    Chord(29, 41, [57, 60, 65, 67], [72, 77], [69, 72, 77, 81], [69, 72, 77]),
    Chord(36, 48, [55, 60, 64, 67], [72, 76], [67, 72, 76, 79], [67, 72, 76]),
    Chord(31, 43, [55, 59, 62, 67], [71, 74], [67, 71, 74, 79], [67, 71, 74]),
]

# 8 小節のメロディ: (小節, 16 分位置, 16 分での長さ, MIDI ノート)
MELODY = [
    (0, 0, 3, 76), (0, 3, 3, 76), (0, 6, 2, 74), (0, 8, 3, 72), (0, 11, 3, 74), (0, 14, 2, 76),
    (1, 0, 3, 72), (1, 3, 3, 72), (1, 6, 2, 69), (1, 8, 6, 69), (1, 14, 2, 67),
    (2, 0, 3, 76), (2, 3, 3, 76), (2, 6, 2, 74), (2, 8, 3, 72), (2, 11, 3, 74), (2, 14, 2, 76),
    (3, 0, 3, 74), (3, 3, 3, 74), (3, 6, 2, 71), (3, 8, 4, 67), (3, 12, 2, 71), (3, 14, 2, 74),
    (4, 0, 3, 76), (4, 3, 3, 76), (4, 6, 2, 74), (4, 8, 3, 72), (4, 11, 3, 74), (4, 14, 2, 76),
    (5, 0, 3, 77), (5, 3, 3, 77), (5, 6, 2, 76), (5, 8, 6, 72), (5, 14, 2, 69),
    (6, 0, 3, 79), (6, 3, 3, 79), (6, 6, 2, 76), (6, 8, 3, 72), (6, 11, 3, 76), (6, 14, 2, 79),
    (7, 0, 3, 81), (7, 3, 3, 79), (7, 6, 2, 74), (7, 8, 8, 71),
]

# ドロップ 2 の締めくくりでは、最後の小節だけ高く駆け上がる
MELODY_CLIMAX = [(7, 0, 3, 84), (7, 3, 3, 83), (7, 6, 2, 79), (7, 8, 8, 74)]

ARP16 = [0, 2, 1, 2, 3, 2, 1, 2, 0, 2, 1, 2, 3, 2, 1, 3]
ACCENTS = {0, 3, 6, 8, 11, 14}
TRESILLO = [(0, 0), (3, 1), (6, 2), (8, 3), (11, 2), (14, 1)]  # (16 分位置, arp の何番目か)


# キックが鳴る拍。セクションの変わり目では一部を抜いて区切りを作る
KICK_BARS = bars((8, 16), (32, 56), (72, 104))
KICK_MUTED_BEATS = {15: {2, 3}, 55: {3}}
KICK_BEATS = [
    b * 4 + q for b in KICK_BARS for q in range(4) if q not in KICK_MUTED_BEATS.get(b, set())
]


def sidechain(depth: float, release: float = 0.6) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが急降下するサイン波の胴鳴りに、909 のクリックを重ねたキック。"""
    n = int(0.36 * SR)
    t = np.arange(n) / SR
    freq = 49.0 + 120.0 * np.exp(-t / 0.045) + 500.0 * np.exp(-t / 0.006)
    body = saturate(sine(freq, n) * np.exp(-t / 0.13), 1.5)
    body = bell(body, 280.0, -4.0, 0.9)  # 箱鳴りする帯域を抑える
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 900.0)
    hit = body.copy()
    add(hit, click, 0, 0.6)
    hit = fade(hp(hit, 28.0), 0.0003, 0.05)
    out = np.zeros(N)
    for b in KICK_BEATS:
        bar = b // 4
        # ドロップを際立たせるため、それ以外の場面では少し抑える
        level = db(-2.0) if bar < 16 or bar >= 96 else db(-1.0) if 48 <= bar < 56 else 1.0
        add(out, hit, b * BEAT, level)
    return stereo(out)


def clap() -> np.ndarray:
    c = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.32 * SR)], 0, 0.08)
    s = fade(hp(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.25 * SR)], 200.0), 0, 0.08)
    hit = c.copy()
    add(hit, s, 0, 0.35)
    out = np.zeros((N, 2))
    for b in bars((12, 16), (32, 56), (72, 100)):
        for q in (1, 3):
            if q not in KICK_MUTED_BEATS.get(b, set()):
                add(out, hit, b * BAR + q * BEAT)
    wet = reverb(out, rt60=0.9, predelay=0.012, bright=0.6, lowcut=500.0, seed=11)
    return hp(out + wet * db(-11), 180.0)


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.07 * SR)], 0, 0.03)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.20 * SR)], 0, 0.07)
    loop_closed = np.zeros((4 * BAR, 2))
    loop_open = np.zeros((4 * BAR, 2))
    velocity = [0.55, 0.28, 0.0, 0.34]  # 裏拍（オープンハットの位置）は空ける
    for i in range(64):
        v = velocity[i % 4] * rng.uniform(0.85, 1.1)
        if v > 0:
            add(loop_closed, closed, i * S16 + int(rng.uniform(0, 0.002) * SR), v)
        if i % 4 == 2:
            add(loop_open, opened, i * S16, 0.8 * rng.uniform(0.92, 1.05))
    out = place(split(pan(mono(loop_closed), 0.18)), bars((12, 16), (32, 56), (72, 104)))
    out += place(split(pan(mono(loop_open), -0.12)), bars((8, 16), (32, 56), (72, 100)))
    out[15 * BAR + 2 * BEAT : 16 * BAR] = 0.0  # ブレイク前の 2 拍は空ける
    level = automate([(0, 1.0), (96, 1.0), (104, 0.25), (108, 0.25)])
    return shelf(hp(out, 500.0), 9000.0, 3.0) * level[:, None]


def tops() -> np.ndarray:
    rng = np.random.default_rng(3)
    ride = fade(load("One Shots/Drums/Ride/Ride 909.aif")[: int(0.30 * SR)], 0, 0.12)
    shaker = load("One Shots/Drums/Shaker/Shaker 808 Reviv.wav")
    loop_ride = np.zeros((4 * BAR, 2))
    loop_shaker = np.zeros((4 * BAR, 2))
    for i in range(64):
        if i % 2 == 0:
            add(loop_ride, ride, i * S16, (0.75 if i % 4 == 2 else 0.4) * rng.uniform(0.9, 1.05))
        add(loop_shaker, shaker, i * S16 + int(rng.uniform(0, 0.003) * SR),
            [0.9, 0.4, 0.7, 0.45][i % 4] * rng.uniform(0.85, 1.1))
    out = place(split(pan(mono(loop_ride), -0.25)), bars((40, 48), (72, 88))) * 0.55
    out += place(split(pan(mono(loop_shaker), 0.3)), bars((36, 56), (76, 96))) * 0.5
    return shelf(hp(out, 800.0), 9000.0, 2.0)


def fills() -> np.ndarray:
    """ビルドアップのスネアロールと、フレーズ終わりのフィル。"""
    snare = fade(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.22 * SR)], 0, 0.08)
    clp = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.18 * SR)], 0, 0.06)
    tom_hi = fade(load("One Shots/Drums/Tom/Tom 909 Hi.aif")[: int(0.30 * SR)], 0, 0.1)
    tom_mid = fade(load("One Shots/Drums/Tom/Tom 909 Mid.aif")[: int(0.34 * SR)], 0, 0.1)
    tom_low = fade(load("One Shots/Drums/Tom/Tom 909 Low.aif")[: int(0.40 * SR)], 0, 0.12)
    out = np.zeros((N, 2))

    def roll(start_bar: int, intense: bool) -> None:
        # 4 分 → 8 分 → 16 分 → 32 分と細かくしながら音量とピッチを上げていく
        steps = []
        for bar in range(8):
            div = [4, 4, 8, 8, 16, 16, 16, 32][bar]
            count = div if bar < 7 else div * 3 // 4  # 最後の 1 拍は空ける
            for i in range(count):
                steps.append(bar * 16 + i * 16 / div)
        for pos in steps:
            prog = pos / 128.0
            hit = repitch(snare, 5.0 * prog**2)
            vel = (0.25 + 0.75 * prog**1.5) * (1.0 if (pos * 2) % 2 == 0 else 0.8)
            start = start_bar * BAR + int(pos * S16)
            add(out, hit, start, vel)
            if prog > 0.5 and (intense or prog > 0.75) and pos % 2 == 0:
                add(out, clp, start, vel * 0.5)

    roll(24, intense=False)
    roll(64, intense=True)

    def snare_fill(bar: int, positions: list[float]) -> None:
        for k, pos in enumerate(positions):
            vel = 0.45 + 0.5 * k / max(1, len(positions) - 1)
            add(out, snare, bar * BAR + int(pos * S16), vel)

    def tom_fill(bar: int) -> None:
        for pos, tom, p in [(8, tom_hi, -0.3), (10, tom_hi, -0.3), (11, tom_mid, 0.0),
                            (13, tom_mid, 0.0), (14, tom_low, 0.3), (15, tom_low, 0.3)]:
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.6)

    snare_fill(15, [8, 10, 12, 13, 14, 15])
    snare_fill(39, [12, 14, 15])
    tom_fill(47)
    snare_fill(47, [12, 13, 14, 15])
    snare_fill(55, [8, 10, 11, 12, 13, 14, 15])
    snare_fill(79, [12, 14, 15])
    tom_fill(87)
    snare_fill(87, [12, 13, 14, 15])
    tom_fill(95)
    snare_fill(103, [12, 14])

    wet = reverb(out, rt60=1.3, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 160.0)


# ================================================================ ベース


def sub() -> np.ndarray:
    x = np.zeros(N)
    for b in range(BARS + TAIL):  # 小節ごとに位相を 0 から始めて、同じ小節が同じ波形になるようにする
        x[b * BAR : (b + 1) * BAR] = fade(sine(midi_hz(CHORDS[b % 4].sub), BAR), 0.004, 0.004)
    x = saturate(x * 0.9, 1.4)
    level = automate([(0, 0), (8, 0), (8.01, 0.7), (16, 0.7), (16.01, 0), (32, 0), (32.01, 1.0),
                      (48, 1.0), (48.01, 0.9), (56, 0.9), (56.01, 0), (72, 0), (72.01, 1.0),
                      (96, 1.0), (104, 0.5), (104.05, 0), (108, 0)])
    x = hp(lp(x * level, 180.0), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.96, release=0.5, curve=1.6)
    x[15 * BAR + 2 * BEAT : 16 * BAR] *= np.linspace(1.0, 0.0, 2 * BEAT)
    return stereo(x)


def bass() -> np.ndarray:
    """裏拍で鳴る中域のベース。"""

    def note(freq: float, gate_n: int, vel: float) -> np.ndarray:
        n = gate_n + int(0.08 * SR)
        t = np.arange(n) / SR
        x = saw(freq, n) * 0.7 + saw(freq * 2.0, n, 0.3) * 0.3 + square(freq, n, 0.1) * 0.35
        x = svf(x, 220.0 + 1500.0 * vel * np.exp(-t / 0.085), q=1.3, poles=4)
        return x * adsr(n, gate_n, 0.003, 0.14, 0.45, 0.04) * vel

    plain = [np.zeros(BAR + 2 * S16) for _ in range(4)]
    jumpy = [np.zeros(BAR + 2 * S16) for _ in range(4)]  # ドロップ 2 用: 小節の最後でオクターブ上に跳ねる
    for b in range(4):
        f = midi_hz(CHORDS[b].bass)
        for pos in (2, 6, 10, 14):
            add(plain[b], note(f, int(1.6 * S16), 1.0), pos * S16)
            add(jumpy[b], note(f * (2.0 if pos == 14 else 1.0), int(1.6 * S16), 1.0), pos * S16)
        for pos, v in ((7, 0.5), (15, 0.55)):
            add(plain[b], note(f, int(0.8 * S16), v), pos * S16)
        for pos in (7, 11):
            add(jumpy[b], note(f, int(0.8 * S16), 0.5), pos * S16)
    out = place(plain, bars((8, 16), (32, 56), (88, 96))) + place(jumpy, bars((72, 88)))
    out[15 * BAR + 2 * BEAT : 16 * BAR] *= np.linspace(1.0, 0.0, 2 * BEAT)[:, None] ** 4
    cutoff = automate([(0, 500), (8, 500), (16, 1100), (32, 1100), (32.01, 6000), (48, 6000),
                       (48.01, 1800), (56, 2600), (72, 2600), (72.01, 7000), (88, 7000),
                       (96, 900), (108, 900)], log=True)
    out = svf(out, cutoff, q=0.8)
    out = saturate(hp(out, 110.0), 1.6)
    return out * sidechain(0.7, 0.45)


# ================================================================ 上モノ


def chords() -> np.ndarray:
    """スーパーソウの和音。ドロップではサイドチェインで大きくうねらせる。"""
    rng = np.random.default_rng(5)
    n = BAR + int(0.2 * SR)
    env = adsr(n, BAR - int(0.02 * SR), 0.012, 0.5, 0.85, 0.07)[:, None]
    segments = []
    for chord in CHORDS:
        seg = np.zeros((n, 2))
        for i, m in enumerate(chord.pad + chord.top):
            f = midi_hz(m)
            x = supersaw(f, n, rng, 24.0, 1.0) * 0.45
            # 左右それぞれに別の位相・デチューンの層を置いて広がりを出す
            x[:, 0] += supersaw(f, n, rng, 27.0, 0.0)[:, 0] * 0.9
            x[:, 1] += supersaw(f, n, rng, 21.0, 0.0)[:, 1] * 0.9
            seg += x * env * (1.0 if i < 4 else 0.7)
        segments.append(seg)
    out = place(segments, bars((24, 48), (60, 96)))
    cutoff = automate([(0, 450), (24, 450), (31.75, 6000), (32, 13000), (48, 13000), (48.01, 350),
                       (60, 350), (64, 900), (71.75, 7000), (72, 15000), (88, 15000), (96, 450),
                       (108, 450)], log=True)
    level = automate([(0, 0), (23.9, 0), (24, 0.4), (31.75, 0.9), (32, 1.0), (48, 1.0), (48.1, 0),
                      (60, 0), (64, 0.4), (71.75, 0.95), (72, 1.0), (88, 1.0), (96, 0.3), (96.1, 0),
                      (108, 0)])
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    for b in (31, 71):  # ドロップ直前の 1 拍は空ける
        out[b * BAR + 3 * BEAT : (b + 1) * BAR] *= np.linspace(1, 0, BEAT)[:, None] ** 4
    air = hp(noise(N, 6), 6000.0) * (level * np.minimum(1.0, cutoff / 9000.0))[:, None] * 0.05
    out = hp(out, 170.0) + air
    out = out * sidechain(0.85, 0.62)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=2.2, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return out + wet * db(-13)


def lead_note(freq: float, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    n = gate_n + int(0.25 * SR)
    t = np.arange(n) / SR
    x = supersaw(freq, n, rng, 15.0, 0.65)
    x += stereo(saw(freq / 2.0, n, rng.random())) * 0.15
    x += stereo(sine(freq, n)) * 0.1
    x = svf(x, 5500.0 + 6000.0 * np.exp(-t / 0.22), q=0.8)
    return x * adsr(n, gate_n, 0.004, 0.2, 0.72, 0.07)[:, None]


def melody(voice, transpose: int = 0, seed: int = 7, climax: bool = False) -> list[np.ndarray]:
    """メロディを 1 小節ずつ（余韻つきで）合成する。"""
    rng = np.random.default_rng(seed)
    segments = [np.zeros((BAR + 2 * SR, 2)) for _ in range(8)]
    notes = [n for n in MELODY if n[0] != 7] + MELODY_CLIMAX if climax else MELODY
    for b, pos, length, m in notes:
        add(segments[b], voice(midi_hz(m + transpose), int(length * S16 * 0.92), rng), pos * S16)
    return segments


def lead() -> np.ndarray:
    out = place(melody(lead_note), bars((28, 48), (68, 80)))
    out += place(melody(lead_note, climax=True), bars((80, 88)))
    out += place(melody(lead_note, 12, seed=8, climax=True), bars((80, 88))) * 0.45
    cutoff = automate([(0, 600), (28, 600), (31.75, 4000), (32, 14000), (68, 14000), (68.01, 700),
                       (71.75, 4500), (72, 14000), (108, 14000)], log=True)
    level = automate([(0, 0), (28, 0.3), (31.75, 0.7), (32, 1.0), (68, 1.0), (68.01, 0.35),
                      (71.75, 0.75), (72, 1.0), (108, 1.0)])
    out = svf(out, cutoff, q=0.8) * level[:, None]
    for b in (31, 71):
        out[b * BAR + 3 * BEAT : (b + 1) * BAR] *= np.linspace(1, 0, BEAT)[:, None] ** 4
    out = hp(out, 250.0)
    out = out * sidechain(0.4, 0.5)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.38, 5000.0) * db(-12)
    wet = reverb(out, rt60=2.6, predelay=0.03, bright=0.5, lowcut=400.0, seed=22)
    return shelf(out + wet * db(-11), 9000.0, 2.0)


def pluck_note(freq: float, vel: float) -> np.ndarray:
    n = int(0.42 * SR)
    t = np.arange(n) / SR
    x = saw(freq, n) + saw(freq * 1.006, n, 0.37) + square(freq / 2.0, n, 0.2) * 0.6
    x = svf(x, 350.0 + 5200.0 * vel * np.exp(-t / 0.06), q=1.6, poles=4)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.13) * vel


def pluck() -> np.ndarray:
    arp = [np.zeros(BAR + int(0.42 * SR)) for _ in range(4)]
    sparse = [np.zeros(BAR + int(0.42 * SR)) for _ in range(4)]
    for b, chord in enumerate(CHORDS):
        for pos in range(16):
            v = 1.0 if pos in ACCENTS else 0.5
            add(arp[b], pluck_note(midi_hz(chord.arp[ARP16[pos]]), v), pos * S16)
        for pos, idx in TRESILLO:
            add(sparse[b], pluck_note(midi_hz(chord.arp[idx]), 0.9), pos * S16)
    out = place(sparse, bars((0, 8), (96, 104)))
    out += place(arp, bars((8, 16), (40, 56), (72, 96)))
    cutoff = automate([(0, 700), (8, 2600), (16, 7000), (40, 7000), (48, 9000), (56, 5000),
                       (72, 9000), (88, 9000), (96, 5000), (104, 500), (108, 500)], log=True)
    level = automate([(0, 1.6), (8, 1.0), (15.5, 1.0), (16, 0.0), (39.9, 0.0), (40, 0.6), (48, 0.6),
                      (48.01, 1.0), (56, 1.0), (72, 0.6), (88, 0.6), (88.01, 0.9), (96, 0.9),
                      (104, 0.5), (108, 0.5)])
    out = svf(out, cutoff, q=0.9) * level[:, None]
    out = hp(out, 220.0)
    out = out * sidechain(0.45, 0.5)
    out = soft_clip(out, 0.65 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.45, 3500.0) * db(-9)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.45, lowcut=400.0, seed=23)
    return out + wet * db(-12)


PIANO_KEYS = [22, 25, 28, 31, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81,
              84, 87, 90, 92, 95, 98, 101, 104, 107]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def piano_note(m: int, vel: float, length: int) -> np.ndarray:
    """Core Library のグランドピアノから一番近い音を選び、ピッチを合わせる。"""
    key = min(PIANO_KEYS, key=lambda k: abs(k - m))
    octave = key // 12 - 2  # Live の表記は C3 = 60
    name = NOTE_NAMES[key % 12] + (f" {-octave}" if octave < 0 else str(octave))
    x = load(f"Multisamples/Grand Piano/GrandPiano {name} mf.aif")
    x = repitch(x, m - key)[:length]
    return fade(x, 0, 0.18) * vel


def piano() -> np.ndarray:
    out = np.zeros((N, 2))

    def chord(bar: int, soft: float = 1.0) -> None:
        c = CHORDS[bar % 4]
        for pos, vel in ((0, 1.0), (6, 0.7), (12, 0.8)):
            start = bar * BAR + pos * S16
            ring = (bar + 1) * BAR - start
            notes = list(c.pad)
            if pos == 0:
                notes = [c.bass - 12, c.bass] + notes
            for i, m in enumerate(notes):
                add(out, piano_note(m, vel * soft * (0.85 if i > 1 else 1.0), ring),
                    start + i * int(0.007 * SR))

    for b in bars((16, 24), (56, 64)):
        chord(b)
    for b in bars((24, 28), (64, 68)):
        chord(b, soft=1.0 - 0.2 * (b % 4))
    # 最後は Am を長く鳴らして終わる
    for i, m in enumerate([33, 45, 57, 60, 64, 69]):
        add(out, piano_note(m, 0.9, int(3.5 * BAR)), BARS * BAR + i * int(0.012 * SR))
    out = hp(out, 70.0)
    wet = reverb(out, rt60=2.8, predelay=0.025, bright=0.45, lowcut=300.0, seed=24)
    return shelf(out + wet * db(-12), 6000.0, 1.5)


def bell_note(freq: float, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    """FM で作る柔らかいベル。"""
    n = gate_n + int(0.9 * SR)
    t = np.arange(n) / SR
    mod = np.sin(2 * np.pi * freq * 2.0 * t) * (2.2 * np.exp(-t / 0.22) + 0.25)
    x = np.sin(2 * np.pi * freq * t + mod)
    x += 0.25 * np.sin(2 * np.pi * freq * 4.0 * t) * np.exp(-t / 0.07)
    x *= np.minimum(1.0, t / 0.003) * np.exp(-t / 0.55)
    return pan(x, rng.uniform(-0.25, 0.25))


def bell_lead() -> np.ndarray:
    out = place(melody(bell_note, 0, seed=9), bars((16, 24), (56, 64)))
    out += place(melody(bell_note, 12, seed=10), bars((56, 64))) * 0.4
    out = hp(out, 300.0)
    out = out + delay(out, 3 * S16 / SR, 0.45, 4500.0) * db(-8)
    wet = reverb(out, rt60=3.2, predelay=0.03, bright=0.5, lowcut=400.0, seed=25)
    return out + wet * db(-9)


def pad_chord(notes: list[int], n: int, env: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += (x + stereo(sine(f / 2.0, n)) * 0.5) * env[:, None]
    return out


def pad() -> np.ndarray:
    rng = np.random.default_rng(13)
    n = BAR + int(1.2 * SR)
    env = adsr(n, BAR, 0.45, 1.0, 0.9, 0.5)
    out = place([pad_chord(c.pad, n, env, rng) for c in CHORDS], bars((0, 28), (56, 68), (96, 104)))
    # 最後の Am を伸ばす
    n = 3 * BAR
    add(out, pad_chord(CHORDS[0].pad, n, adsr(n, int(1.5 * BAR), 0.3, 1.0, 0.9, 1.6), rng), BARS * BAR)
    lfo = 1.0 + 0.25 * np.sin(2 * np.pi * np.arange(N) / (8 * BAR))
    cutoff = automate([(0, 700), (8, 1800), (16, 1400), (24, 1800), (28, 2600), (56, 1600),
                       (64, 2200), (68, 3000), (96, 1800), (104, 1200), (108, 700)], log=True) * lfo
    level = automate([(0, 0.9), (8, 1.1), (8.01, 0.5), (16, 0.5), (16.01, 1.0), (24, 1.0), (28, 0.0),
                      (56, 0.0), (56.01, 1.0), (64, 1.0), (68, 0.0), (96, 0.0), (96.01, 0.6),
                      (104, 0.9), (108, 0.9)])
    out = svf(out, cutoff, q=0.8, poles=4) * level[:, None]
    out = hp(out, 180.0)
    low = lp(out, 300.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    wet = reverb(out, rt60=4.5, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


def choir() -> np.ndarray:
    """Core Library のクワイア（実音 C5）をピッチを変えて和音にする。"""
    src = load("One Shots/Vocal/Vocal Choir Pure C4.wav")[int(0.15 * SR) :]
    n = BAR + int(0.6 * SR)
    env = adsr(n, BAR, 0.25, 1.0, 1.0, 0.3)[:, None]
    segments = []
    for chord in CHORDS:
        seg = np.zeros((n, 2))
        for i, m in enumerate(chord.choir):
            seg += repitch(src, m - 72)[:n] * env * (1.0 if i == 2 else 0.8)
        segments.append(seg)
    out = place(segments, bars((56, 72), (80, 96)))
    level = automate([(0, 0), (56, 0.0), (58, 0.8), (64, 0.8), (71.75, 1.0), (72, 0.0), (80, 0.0),
                      (80.01, 0.55), (88, 0.55), (96, 0.0), (108, 0.0)])
    out = hp(out * level[:, None], 300.0)
    out = out * sidechain(0.6, 0.6)
    wet = reverb(out, rt60=3.5, predelay=0.03, bright=0.45, lowcut=400.0, seed=27)
    return shelf(out * db(-3) + wet * db(-6), 8000.0, -2.0)


# ================================================================ FX


def riser() -> np.ndarray:
    """ノイズと上昇音のライザー、ドロップ後のダウンリフター。"""
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tone: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 250.0 * (48.0**p), q=2.5, mode="bp") * 2.0
        x += svf(noise(n, seed + 1), 400.0 * (30.0**p), q=0.8, mode="hp") * 0.25 * p[:, None]
        if tone:
            f = 220.0 * 4.0**p
            x += stereo(svf(saw(f, n) + saw(f * 1.01, n, 0.5), 600.0 + 5000.0 * p, q=1.0)) * 0.3
            trem = 0.6 + 0.4 * np.sin(2 * np.pi * np.arange(n) / (S16 * 2))  # 8 分のトレモロ
            x *= (1.0 - p * 0.5 + p * 0.5 * trem)[:, None]
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0, 0.01), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 9000.0 * (0.03**p), q=1.8, mode="lp")
        x *= ((1.0 - p) ** 2.5)[:, None] * level
        add(out, fade(x, 0.005, 0), start_bar * BAR)

    up(8, 2, 0.5, 30, False)
    up(16, 2, 0.6, 32, False)
    up(31.75, 7.75, 1.0, 34, True)
    up(48, 1, 0.4, 36, False)
    up(56, 2, 0.6, 38, False)
    up(71.75, 7.75, 1.1, 40, True)
    up(80, 1, 0.4, 42, False)
    up(88, 2, 0.6, 44, False)
    up(96, 2, 0.5, 46, False)
    for b, lv, seed in ((16, 0.6, 50), (32, 0.8, 52), (56, 0.6, 54), (72, 0.8, 56), (96, 0.6, 58)):
        down(b, 4, lv, seed)
    out = hp(out, 220.0)
    wet = reverb(out, rt60=2.4, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return out + wet * db(-9)


def impact() -> np.ndarray:
    """セクションの頭のクラッシュとインパクト、頭に向かうリバースシンバル。"""
    crash = load("One Shots/Drums/Cymbal/Crash 909.aif")
    slam = load("One Shots/FX/Impact Slam.wav")[: int(3.0 * SR)]
    dry = np.zeros((N, 2))
    for b, lv in ((8, 0.6), (32, 1.0), (40, 0.5), (48, 0.7), (72, 1.0), (80, 0.5), (88, 0.7), (96, 0.6)):
        add(dry, hp(crash, 400.0), b * BAR, lv * 0.6)
    # キックと重なる所は低域を削り、ブレイクの頭は低域ごと鳴らす
    for b, lv, cut in ((16, 0.8, 35.0), (32, 0.8, 140.0), (56, 0.8, 35.0), (72, 0.9, 140.0), (104, 1.0, 35.0)):
        add(dry, fade(hp(slam, cut), 0, 0.5), b * BAR, lv * 0.7)
    for b in (16, 56, 104):  # 低い「ドーン」
        n = int(2.2 * SR)
        t = np.arange(n) / SR
        boom = sine(38.0 + 50.0 * np.exp(-t / 0.12), n) * np.exp(-t / 0.55)
        add(dry, stereo(fade(boom, 0.002, 0.3)), b * BAR, 0.55)
    wet = reverb(dry, rt60=3.0, predelay=0.0, bright=0.55, lowcut=300.0, seed=29)
    out = dry + wet * db(-8)
    # リバース: 残響つきのクラッシュを逆再生して、セクションの頭で終わらせる
    n = 2 * BAR
    src = np.zeros((n, 2))
    add(src, hp(crash, 500.0), 0)
    src = src + reverb(src, rt60=2.5, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.45
    for b in (8, 16, 32, 48, 56, 72, 88, 96, 104):
        add(out, rev, b * BAR - n)
    return out


# ================================================================ ミックス


DROP = (32, 48)
BREAK = (16, 24)

TRACKS = [
    Part("Kick", kick, -13.0, DROP, 14, 4),
    Part("Clap", clap, -32.5, DROP, 15, 4),
    Part("Hats", hats, -28.5, DROP, 17, 4),
    Part("Tops", tops, -33.0, DROP, 16, 4),
    Part("Fills", fills, -23.0, (24, 32), 28, 8),
    Part("Sub", sub, -18.0, DROP, 9, 4),
    Part("Bass", bass, -20.5, DROP, 22, 4),
    Part("Chords", chords, -18.0, DROP, 24, 8),
    Part("Lead", lead, -17.5, DROP, 12, 8),
    Part("Pluck", pluck, -21.5, (48, 56), 21, 8),
    Part("Piano", piano, -18.0, BREAK, 18, 8),
    Part("Bell", bell_lead, -22.0, BREAK, 20, 8),
    Part("Pad", pad, -25.0, BREAK, 19, 8),
    Part("Choir", choir, -23.0, (56, 64), 26, 8),
    Part("Riser", riser, -25.0, (24, 32), 41, 8),
    Part("Impact", impact, -33.0, DROP, 27, 8),
]
