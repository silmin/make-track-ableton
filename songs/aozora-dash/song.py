"""「Aozora Dash」: 168 BPM / C メジャーの、明るいゲーム BGM 風エレクトロポップ。

音色は立ち上がりが速く減衰の短いもの（プラック、ミュージックボックス、マリンバ、チェレスタ）を
細かく動かし、かわいく、コロコロした感じにする。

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

TITLE = "Aozora Dash"
GRID = Grid(168, bars=136)
LIMITER = (5.8, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (32, 16)  # Live のループ範囲 (開始小節, 小節数)。サビ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# (名前, 開始小節, 小節数)。どのセクションも 8 小節の倍数から始まる
SECTIONS = [
    ("Intro", 0, 8),
    ("Verse 1", 8, 16),
    ("Pre 1", 24, 8),
    ("Chorus 1", 32, 16),
    ("Post", 48, 8),
    ("Breakdown", 56, 8),
    ("Verse 2", 64, 16),
    ("Pre 2", 80, 8),
    ("Chorus 2", 88, 16),
    ("Chorus 3", 104, 16),
    ("Outro", 120, 16),
    ("End", 136, TAIL),
]
KIND = {"Intro": "intro", "Verse 1": "verse", "Pre 1": "pre", "Chorus 1": "chorus", "Post": "post",
        "Breakdown": "break", "Verse 2": "verse", "Pre 2": "pre", "Chorus 2": "chorus",
        "Chorus 3": "chorus", "Outro": "outro", "End": "end"}


def kind(bar: int) -> str:
    for name, start, length in SECTIONS:
        if start <= bar < start + length:
            return KIND[name]
    return "end"


class Chord(NamedTuple):
    name: str
    root: int  # ベースの音
    pad: list[int]  # 和音の 4 音
    arp: list[int]  # アルペジオに使う 4 音（1 オクターブ上）


F = Chord("F", 41, [53, 57, 60, 64], [65, 69, 72, 76])
G = Chord("G", 43, [55, 59, 62, 67], [67, 71, 74, 79])
EM = Chord("Em7", 40, [55, 59, 62, 64], [64, 67, 71, 74])
AM = Chord("Am7", 45, [57, 60, 64, 67], [69, 72, 76, 79])
DM = Chord("Dm7", 38, [57, 60, 62, 65], [62, 65, 69, 72])
C = Chord("C", 36, [55, 60, 64, 67], [67, 72, 76, 79])

PROG = {
    "chorus": [F, G, EM, AM, DM, EM, F, G],  # 王道進行から始まる 8 小節
    "verse": [F, G, EM, AM, DM, G, C, C],
    "pre": [DM, EM, F, G, DM, EM, F, G],
}


def chord_at(bar: int) -> Chord:
    k = kind(bar)
    if k == "end":
        return C
    return PROG.get(k, PROG["chorus"])[bar % 8]


# メロディ: (8 小節の中の小節, 16 分位置, 16 分での長さ, MIDI ノート)
VERSE_MEL = [
    (0, 0, 2, 69), (0, 2, 2, 72), (0, 4, 2, 72), (0, 6, 2, 74), (0, 8, 4, 76), (0, 12, 2, 74), (0, 14, 2, 72),
    (1, 0, 6, 74), (1, 6, 2, 71), (1, 8, 4, 67), (1, 12, 2, 71), (1, 14, 2, 74),
    (2, 0, 2, 76), (2, 2, 2, 74), (2, 4, 2, 76), (2, 6, 2, 79), (2, 8, 6, 76), (2, 14, 2, 74),
    (3, 0, 8, 72), (3, 8, 2, 69), (3, 10, 2, 71), (3, 12, 2, 72), (3, 14, 2, 74),
    (4, 0, 2, 77), (4, 2, 2, 76), (4, 4, 2, 74), (4, 6, 2, 72), (4, 8, 4, 74), (4, 12, 4, 69),
    (5, 0, 2, 71), (5, 2, 2, 72), (5, 4, 4, 74), (5, 8, 4, 79), (5, 12, 2, 77), (5, 14, 2, 74),
    (6, 0, 6, 76), (6, 6, 2, 74), (6, 8, 4, 72), (6, 12, 4, 67),
    (7, 0, 8, 72), (7, 12, 2, 67), (7, 14, 2, 69),
]
PRE_MEL = [
    (0, 0, 2, 74), (0, 2, 2, 74), (0, 4, 2, 72), (0, 6, 4, 74), (0, 12, 4, 69),
    (1, 0, 2, 76), (1, 2, 2, 76), (1, 4, 2, 74), (1, 6, 4, 76), (1, 12, 4, 71),
    (2, 0, 2, 77), (2, 2, 2, 77), (2, 4, 2, 76), (2, 6, 4, 77), (2, 12, 4, 72),
    (3, 0, 8, 79), (3, 8, 4, 74), (3, 12, 4, 77),
    (4, 0, 2, 74), (4, 2, 2, 74), (4, 4, 2, 72), (4, 6, 4, 74), (4, 12, 4, 69),
    (5, 0, 2, 76), (5, 2, 2, 76), (5, 4, 2, 74), (5, 6, 4, 76), (5, 12, 4, 71),
    (6, 0, 2, 77), (6, 2, 2, 77), (6, 4, 2, 79), (6, 6, 4, 81), (6, 12, 4, 77),
    (7, 0, 4, 74), (7, 4, 4, 76), (7, 8, 4, 79),
]
CHORUS_MEL = [
    (0, 0, 3, 76), (0, 3, 3, 77), (0, 6, 2, 79), (0, 8, 4, 81), (0, 12, 2, 79), (0, 14, 2, 77),
    (1, 0, 3, 76), (1, 3, 3, 74), (1, 6, 2, 74), (1, 8, 2, 71), (1, 10, 2, 74), (1, 12, 4, 79),
    (2, 0, 3, 79), (2, 3, 3, 76), (2, 6, 2, 74), (2, 8, 4, 76), (2, 12, 2, 71), (2, 14, 2, 74),
    (3, 0, 6, 72), (3, 6, 2, 71), (3, 8, 2, 72), (3, 10, 2, 74), (3, 12, 4, 76),
    (4, 0, 3, 77), (4, 3, 3, 76), (4, 6, 2, 74), (4, 8, 4, 77), (4, 12, 4, 81),
    (5, 0, 3, 79), (5, 3, 3, 76), (5, 6, 2, 74), (5, 8, 4, 79), (5, 12, 4, 83),
    (6, 0, 3, 84), (6, 3, 3, 83), (6, 6, 2, 81), (6, 8, 2, 79), (6, 10, 2, 77), (6, 12, 2, 76), (6, 14, 2, 77),
    (7, 0, 8, 79), (7, 8, 2, 74), (7, 10, 2, 76), (7, 12, 2, 77), (7, 14, 2, 79),
]
# 最後のサビの締めくくり。最後の小節だけ高く上がる
CLIMAX_END = [(7, 0, 4, 79), (7, 4, 4, 83), (7, 8, 8, 86)]

ARP16 = [0, 1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 2]  # コロコロ上下するアルペジオ
ACCENTS = {0, 3, 6, 8, 11, 14}


# ================================================================ リズム


def kick_steps(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。"""
    k = kind(bar)
    four = [0, 4, 8, 12]
    if k == "intro":
        return [] if bar < 4 else ([0, 4, 8] if bar == 7 else four)
    if k == "verse":
        return [0, 6, 8, 14] if bar % 2 else [0, 6, 8]
    if k == "pre":
        if bar % 8 < 4:
            return [] if bar >= 80 else [0, 8]
        return [0, 4, 8] if bar % 8 == 7 else four
    if k in ("chorus", "post"):
        return [0, 4, 8] if bar in (47, 119) else four
    if k == "break":
        return []
    if k == "outro":
        return four if bar < 128 else [0, 8] if bar < 135 else [0]
    return [0] if bar == BARS else []


KICK_BEATS = [b * 4 + s / 4 for b in range(BARS + 1) for s in kick_steps(b)]


def sidechain(depth: float, release: float = 0.5) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


def backbeat(bar: int) -> bool:
    k = kind(bar)
    if k == "intro":
        return bar >= 4
    if k == "pre":
        return bar < 28
    return k in ("verse", "chorus", "post", "outro") and bar < 134


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが急降下するサイン波の胴鳴りに、短いクリックを重ねた軽めのキック。"""
    n = int(0.28 * SR)
    t = np.arange(n) / SR
    freq = 52.0 + 130.0 * np.exp(-t / 0.035) + 600.0 * np.exp(-t / 0.005)
    body = saturate(sine(freq, n) * np.exp(-t / 0.1), 1.4)
    body = bell(body, 300.0, -4.0, 0.9)
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 1500.0)
    hit = body.copy()
    add(hit, click, 0, 0.7)
    hit = bell(fade(hp(hit, 30.0), 0.0003, 0.04), 450.0, -3.0, 1.0)
    out = np.zeros(N)
    for b in range(BARS + 1):
        level = db(-2.0) if kind(b) in ("verse", "intro") else 1.0
        for s in kick_steps(b):
            add(out, hit, b * BAR + s * S16, level * (0.8 if s in (6, 14) else 1.0))
    return stereo(out)


def snare() -> np.ndarray:
    """アコースティックのスネアに、明るいクラップを重ねる。"""
    sn = fade(load("One Shots/Drums/Snare/Snare Acoustic Crystal.aif")[: int(0.28 * SR)], 0, 0.08)
    cl = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.25 * SR)], 0, 0.08)
    hit = sn.copy()
    add(hit, hp(cl, 600.0), int(0.004 * SR), 0.45)
    out = np.zeros((N, 2))
    for b in range(BARS):
        if backbeat(b):
            for s in (4, 12):
                if not (b in (47, 119) and s == 12):
                    add(out, hit, b * BAR + s * S16)
        elif kind(b) == "break" and b >= 60:
            add(out, hit, b * BAR + 12 * S16, 0.6)
    wet = reverb(out, rt60=1.0, predelay=0.01, bright=0.6, lowcut=400.0, seed=11)
    return shelf(hp(out + wet * db(-11), 150.0), 5000.0, 4.0)


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed Acoustic Fast.aif")[: int(0.08 * SR)], 0, 0.03)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open Acoustic Core.wav")[: int(0.22 * SR)], 0, 0.08)
    out = np.zeros((N, 2))
    v16 = [0.6, 0.25, 0.4, 0.28]
    for b in range(BARS):
        k = kind(b)
        dense = k in ("chorus", "post") or (k == "outro" and b < 128)
        sparse = k in ("verse", "pre") or (k == "intro" and b >= 4) or (k == "break" and b >= 60) \
            or (k == "outro" and b < 134)
        for i in range(16):
            if dense and i % 4 != 2:
                v = v16[i % 4]
            elif sparse and i % 2 == 0:
                v = 0.5 if i % 4 == 0 else 0.38
            else:
                continue
            p = 0.2 if i % 2 == 0 else -0.1
            add(out, pan(mono(closed), p), b * BAR + i * S16 + int(rng.uniform(0, 0.002) * SR),
                v * rng.uniform(0.88, 1.08))
        if dense:
            for i in (2, 6, 10, 14):
                add(out, pan(mono(opened), -0.15), b * BAR + i * S16, 0.55 * rng.uniform(0.92, 1.05))
    out[47 * BAR + 12 * S16 : 48 * BAR] = 0.0  # ブレイク前の 1 拍は空ける
    return shelf(shelf(hp(out, 500.0), 9000.0, 2.0), 5000.0, 4.0)


def tops() -> np.ndarray:
    """タンバリンの 16 分と、最後のサビのライド。"""
    rng = np.random.default_rng(3)
    tamb = fade(load("One Shots/Drums/Tambourine/Tamb Short.aif")[: int(0.15 * SR)], 0, 0.05)
    ride = fade(load("One Shots/Drums/Ride/Ride Stick Clean.wav")[: int(0.5 * SR)], 0, 0.2)
    out = np.zeros((N, 2))
    for b in range(BARS):
        k = kind(b)
        if k in ("chorus", "post") or (k == "verse" and b % 16 >= 8):
            for i in range(16):
                add(out, pan(mono(tamb), 0.35), b * BAR + i * S16 + int(rng.uniform(0, 0.003) * SR),
                    [0.9, 0.35, 0.6, 0.4][i % 4] * rng.uniform(0.85, 1.1))
        if 104 <= b < 120:
            for q in range(4):
                add(out, pan(mono(ride), -0.3), b * BAR + q * BEAT, (0.8 if q % 2 else 0.55))
    return shelf(shelf(hp(out, 900.0), 9000.0, 1.5), 5000.0, 4.0)


def fills() -> np.ndarray:
    """サビ前のスネアロールと、フレーズ終わりのタムとスネアのフィル。"""
    sn = fade(load("One Shots/Drums/Snare/Snare Acoustic Crystal.aif")[: int(0.2 * SR)], 0, 0.07)
    tom_hi = fade(load("One Shots/Drums/Tom/Tom Mid Acoustic Light.wav")[: int(0.3 * SR)], 0, 0.1)
    tom_mid = fade(load("One Shots/Drums/Tom/Tom Mid Acoustic Strong.wav")[: int(0.34 * SR)], 0, 0.1)
    tom_low = fade(load("One Shots/Drums/Tom/Tom Low Acoustic.wav")[: int(0.4 * SR)], 0, 0.12)
    out = np.zeros((N, 2))

    def roll(start_bar: int) -> None:
        # 4 小節で 8 分 → 16 分 → 3 連 16 分 → 32 分と細かくしながら上げていく
        for bar in range(4):
            div = [8, 16, 24, 32][bar]
            count = div if bar < 3 else div * 3 // 4  # 最後の 1 拍は空ける
            for i in range(count):
                pos = bar * 16 + i * 16 / div
                prog = pos / 64.0
                add(out, repitch(sn, 4.0 * prog**2), start_bar * BAR + int(pos * S16),
                    0.25 + 0.75 * prog**1.4)

    roll(28)
    roll(84)

    def snare_fill(bar: int, positions: list[float]) -> None:
        for k, pos in enumerate(positions):
            add(out, sn, bar * BAR + int(pos * S16), 0.45 + 0.5 * k / max(1, len(positions) - 1))

    def tom_fill(bar: int) -> None:
        for pos, tom, p in [(8, tom_hi, -0.35), (9, tom_hi, -0.35), (10, tom_mid, 0.0),
                            (11, tom_mid, 0.0), (12, tom_low, 0.35), (13, tom_low, 0.35)]:
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.7)

    for b in (15, 71):
        snare_fill(b, [12, 14, 15])
    for b in (23, 79, 127):
        snare_fill(b, [8, 10, 12, 13, 14, 15])
    for b in (7, 39, 95, 111):
        snare_fill(b, [13, 14, 15])
    for b in (47, 103, 119):
        tom_fill(b)
    snare_fill(63, [4, 6, 8, 10, 12, 13, 14, 15])
    wet = reverb(out, rt60=1.2, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 140.0)


# ================================================================ ベース


BASS_FULL = [(0, 0, 2, 1.0), (2, 12, 1, 0.6), (3, 0, 1, 0.7), (4, 12, 2, 0.85), (6, 0, 2, 0.9),
             (8, 0, 2, 1.0), (10, 12, 1, 0.6), (11, 0, 1, 0.7), (12, 12, 2, 0.85), (14, 7, 2, 0.8)]
BASS_VERSE = [(0, 0, 4, 1.0), (6, 0, 2, 0.8), (8, 0, 4, 0.95), (12, 12, 2, 0.75), (14, 0, 2, 0.8)]
BASS_PRE = [(i * 2, 0, 2, 0.9 if i % 2 else 1.0) for i in range(8)]


def bass_note(m: int, gate_n: int, vel: float) -> np.ndarray:
    """矩形波のはじくような中域と、サイン波の芯。音の頭で位相を 0 から始める。"""
    n = gate_n + int(0.05 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = square(f, n, 0.0, 0.35) * 0.8 + saw(f, n) * 0.4
    x = svf(x, 180.0 + 2600.0 * vel * np.exp(-t / 0.045), q=1.1, poles=4)
    x += sine(f, n) * 0.9
    return x * adsr(n, gate_n, 0.002, 0.12, 0.6, 0.03) * vel


def bass() -> np.ndarray:
    cache: dict[tuple, np.ndarray] = {}
    out = np.zeros(N)
    for b in range(BARS + 1):
        k = kind(b)
        if k in ("chorus", "post") or (k == "outro" and b < 128) or (k == "intro" and b >= 4):
            pat = BASS_FULL
        elif k == "verse" or (k == "outro" and b < 135):
            pat = BASS_VERSE
        elif k == "pre" and not 80 <= b < 84:
            pat = BASS_PRE if b % 8 < 7 else BASS_PRE[:6]
        elif k == "break" and b >= 60:
            pat = [(0, 0, 8, 0.8), (8, 0, 8, 0.8)]
        elif b == BARS or b == 135:
            pat = [(0, 0, 14, 1.0)]
        else:
            continue
        root = chord_at(b).root
        for pos, off, length, vel in pat:
            key = (root + off, length, vel)
            if key not in cache:
                cache[key] = bass_note(root + off, int(length * S16 * 0.85), vel)
            add(out, cache[key], b * BAR + pos * S16)
    out = hp(saturate(out * 0.8, 1.3), 32.0)
    out = stereo(out) * sidechain(0.35, 0.4)
    return out


# ================================================================ 和音


def chords() -> np.ndarray:
    """裏拍で跳ねる、明るいシンセの和音のスタブ。"""
    rng = np.random.default_rng(5)
    cache: dict[str, np.ndarray] = {}

    def stab(c: Chord) -> np.ndarray:
        if c.name not in cache:
            n = int(1.5 * S16) + int(0.12 * SR)
            t = np.arange(n) / SR
            seg = np.zeros((n, 2))
            for m in c.pad[1:] + [c.pad[0] + 12]:
                seg += supersaw(midi_hz(m), n, rng, 14.0, 0.9)
            seg = svf(seg, 900.0 + 6000.0 * np.exp(-t / 0.07), q=0.9)
            cache[c.name] = seg * adsr(n, int(1.5 * S16), 0.002, 0.08, 0.5, 0.04)[:, None]
        return cache[c.name]

    out = np.zeros((N, 2))
    for b in range(BARS):
        k = kind(b)
        if k in ("chorus", "post") or (k == "outro" and b < 128):
            steps = [2, 6, 10, 14]
        elif k == "verse" and b % 16 >= 8:
            steps = [3, 6, 10, 14]
        elif k == "pre" and b % 8 >= 4:
            steps = [2, 6, 10, 14]
        else:
            continue
        for s in steps:
            add(out, stab(chord_at(b)), b * BAR + s * S16, 1.0 if s != 3 else 0.8)
    out = hp(out, 250.0)
    wet = reverb(out, rt60=1.4, predelay=0.02, bright=0.55, lowcut=400.0, seed=21)
    return shelf(shelf(out + wet * db(-12), 6000.0, 4.0), 500.0, -4.0, "low")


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
    return fade(x, 0, 0.08) * vel


def piano() -> np.ndarray:
    """跳ねるリズムで刻むピアノ。ブレイクダウンでは分散和音、最後は C を長く鳴らす。"""
    out = np.zeros((N, 2))
    rhythm = [(0, 3, 1.0), (3, 3, 0.75), (6, 4, 0.85), (10, 2, 0.7), (12, 4, 0.8)]
    for b in range(BARS):
        k = kind(b)
        c = chord_at(b)
        right = [m + 12 for m in c.pad]
        if k == "break":
            for i in range(16):
                notes = [c.root + 12, c.root + 19] + right
                m = notes[[0, 1, 2, 3, 4, 5, 4, 3][i % 8]]
                add(out, piano_note(m, 0.7 + 0.2 * (i % 4 == 0), 6 * S16), b * BAR + i * S16)
            continue
        if k == "end":
            continue
        soft = 0.75 if k in ("verse", "pre") else 0.9
        for pos, length, vel in rhythm:
            start = b * BAR + pos * S16
            ring = int(length * S16 * 0.95)
            notes = ([c.root + 12] if pos == 0 else []) + right
            for i, m in enumerate(notes):
                add(out, piano_note(m, vel * soft, ring), start + i * int(0.004 * SR))
    for i, m in enumerate([36, 48, 55, 64, 67, 72, 76]):
        add(out, piano_note(m, 0.9, int(3.5 * BAR)), BARS * BAR + i * int(0.01 * SR))
    out = hp(out, 90.0)
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.5, lowcut=300.0, seed=24)
    return shelf(out + wet * db(-12), 5000.0, 2.0)


def strings() -> np.ndarray:
    """Core Library のストリングス（実音 C5）をピッチを変えて伸ばす和音にする。"""
    src = load("One Shots/Instrument/Strings/Strings Ens C4.wav")
    n = BAR + int(0.5 * SR)
    env = adsr(n, BAR, 0.12, 1.0, 1.0, 0.35)[:, None]
    cache: dict[str, np.ndarray] = {}
    out = np.zeros((N, 2))
    for b in range(BARS):
        k = kind(b)
        if k not in ("intro", "pre", "chorus", "break") and not (k == "outro" and b < 128):
            continue
        c = chord_at(b)
        if c.name not in cache:
            seg = np.zeros((n, 2))
            for m in c.pad[1:] + [c.pad[0] + 12]:
                seg += repitch(src, m + 12 - 72)[:n] * env
            cache[c.name] = seg
        add(out, cache[c.name], b * BAR)
    n = 4 * BAR
    seg = np.zeros((n, 2))
    for m in [67, 72, 76, 79]:
        x = repitch(src, m - 72)[:n]
        seg[: len(x)] += x
    add(out, fade(seg, 0.05, 2.5), BARS * BAR)
    level = automate([(0, 1.0), (56, 1.0), (56.01, 1.3), (64, 1.3), (64.01, 1.0), (140, 1.0)])
    out = hp(out * level[:, None], 200.0) * sidechain(0.4, 0.6)
    wet = reverb(out, rt60=2.5, predelay=0.03, bright=0.45, lowcut=300.0, seed=26)
    return out + wet * db(-8)


# ================================================================ 旋律


def melody_lines() -> dict[str, list[tuple[int, list]]]:
    """パートごとに、(8 小節の頭の小節, その 8 小節のメロディ) の並びを返す。"""
    climax = [n for n in CHORUS_MEL if n[0] != 7] + CLIMAX_END
    return {
        "lead": [(8, VERSE_MEL), (16, VERSE_MEL), (24, PRE_MEL), (32, CHORUS_MEL), (40, CHORUS_MEL),
                 (64, VERSE_MEL), (72, VERSE_MEL), (80, PRE_MEL), (88, CHORUS_MEL), (96, CHORUS_MEL),
                 (104, CHORUS_MEL), (112, climax)],
        "lead_hi": [(104, CHORUS_MEL), (112, climax)],
        "bell": [(0, CHORUS_MEL), (48, CHORUS_MEL), (56, CHORUS_MEL), (120, CHORUS_MEL),
                 (128, [n for n in CHORUS_MEL if n[0] < 4])],
        "bell_double": [(32, CHORUS_MEL), (40, CHORUS_MEL), (72, VERSE_MEL), (88, CHORUS_MEL),
                        (96, CHORUS_MEL), (104, CHORUS_MEL), (112, climax)],
    }


def play(lines: list[tuple[int, list]], voice, transpose: int = 0, gain: float = 1.0,
         out: np.ndarray | None = None) -> np.ndarray:
    """メロディを並べる。同じ音程と長さの音は 1 回だけ合成して使い回す。"""
    out = np.zeros((N, 2)) if out is None else out
    cache: dict[tuple, np.ndarray] = {}
    for start, mel in lines:
        for b, pos, length, m in mel:
            key = (m + transpose, length)
            if key not in cache:
                cache[key] = voice(m + transpose, int(length * S16 * 0.9))
            add(out, cache[key], (start + b) * BAR + pos * S16, gain)
    return out


def lead_verse_note(m: int, gate_n: int) -> np.ndarray:
    """細い矩形波を左右でわずかにデチューンした、かわいいリード。"""
    n = gate_n + int(0.12 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = pan(square(f, n, 0.0, 0.25), -0.25) + pan(square(f * 1.004, n, 0.3, 0.25), 0.25)
    x += stereo(sine(f * 2.0, n)) * 0.15 * np.exp(-t / 0.05)[:, None]  # 音の頭のきらめき
    x = svf(x, 3500.0 + 5000.0 * np.exp(-t / 0.06), q=0.8)
    return x * adsr(n, gate_n, 0.002, 0.12, 0.6, 0.05)[:, None] * 0.6


def lead_chorus_note(m: int, gate_n: int) -> np.ndarray:
    n = gate_n + int(0.15 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    rng = np.random.default_rng(m * 7 + gate_n % 97)
    x = supersaw(f, n, rng, 14.0, 0.7)
    x += pan(square(f, n, 0.0, 0.3), -0.3) * 0.35 + pan(square(f * 1.003, n, 0.5, 0.3), 0.3) * 0.35
    x = svf(x, 5000.0 + 6000.0 * np.exp(-t / 0.15), q=0.8)
    return x * adsr(n, gate_n, 0.003, 0.15, 0.7, 0.06)[:, None]


def lead() -> np.ndarray:
    lines = melody_lines()
    verse = [(s, m) for s, m in lines["lead"] if kind(s) in ("verse", "pre")]
    chorus = [(s, m) for s, m in lines["lead"] if kind(s) == "chorus"]
    out = play(verse, lead_verse_note)
    play(chorus, lead_chorus_note, out=out)
    play(lines["lead_hi"], lead_chorus_note, 12, 0.4, out=out)
    out = hp(out, 250.0)
    out = out * sidechain(0.25, 0.5)
    out = soft_clip(out, 0.7 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0) * db(-12)
    wet = reverb(out, rt60=1.8, predelay=0.03, bright=0.5, lowcut=400.0, seed=22)
    return shelf(out + wet * db(-12), 6000.0, 4.0)


def music_box_note(m: int, gate_n: int) -> np.ndarray:
    """ミュージックボックス（実音 C5）をピッチを変えて鳴らす。"""
    src = load("One Shots/Instrument/Mallets/Music Box C4.aif")
    x = repitch(src, m - 72)[: gate_n + int(0.5 * SR)]
    return fade(x, 0, 0.3)


def bells() -> np.ndarray:
    lines = melody_lines()
    out = play(lines["bell"], music_box_note, 12)
    play(lines["bell_double"], music_box_note, 12, 0.45, out=out)
    level = automate([(0, 0.8), (4, 0.8), (4.01, 1.0), (140, 1.0)])
    out = hp(out * level[:, None], 400.0)
    out = out + delay(out, 3 * S16 / SR, 0.4, 6000.0) * db(-9)
    wet = reverb(out, rt60=2.2, predelay=0.03, bright=0.55, lowcut=500.0, seed=25)
    return shelf(out + wet * db(-10), 5000.0, 4.0)


def pluck_note(m: int, vel: float) -> np.ndarray:
    """立ち上がりにクリックのある、短いプラック。"""
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = saw(f, n) + square(f * 2.0, n, 0.0, 0.5) * 0.3
    x = svf(x, 600.0 + 7000.0 * vel * np.exp(-t / 0.03), q=1.4, poles=4)
    x += sine(f * 4.0, n) * 0.25 * np.exp(-t / 0.008)  # クリック
    return x * np.minimum(1.0, t / 0.001) * np.exp(-t / 0.07) * vel


def pluck() -> np.ndarray:
    """16 分で上下するアルペジオ。"""
    cache: dict[tuple, np.ndarray] = {}
    out = np.zeros((N, 2))
    for b in range(BARS):
        k = kind(b)
        if not (k in ("intro", "chorus", "post", "pre") or (k == "verse" and b % 16 >= 8)
                or (k == "outro" and b < 132)):
            continue
        c = chord_at(b)
        for i in range(16):
            m = c.arp[ARP16[i]]
            v = 1.0 if i in ACCENTS else 0.55
            if (m, v) not in cache:
                cache[(m, v)] = pluck_note(m, v)
            add(out, pan(cache[(m, v)], 0.45 if i % 2 else -0.45), b * BAR + i * S16)
    cutoff = automate([(0, 900), (4, 3000), (8, 9000), (140, 9000)], log=True)
    out = svf(out, cutoff, q=0.7)
    out = hp(out, 300.0) * sidechain(0.3, 0.5)
    out = out + delay(out, 3 * S16 / SR, 0.4, 4500.0) * db(-10)
    wet = reverb(out, rt60=1.5, predelay=0.02, bright=0.5, lowcut=400.0, seed=23)
    return shelf(out + wet * db(-13), 6000.0, 4.0)


def mallet() -> np.ndarray:
    """マリンバで和音を転がす。アクセントの前に 32 分の装飾を入れてコロコロさせる。"""
    src = load("One Shots/Instrument/Mallets/Marimba Cloth C3.aif")
    cache: dict[int, np.ndarray] = {}

    def note(m: int) -> np.ndarray:
        if m not in cache:
            cache[m] = mono(fade(repitch(src, m - 60)[: int(0.5 * SR)], 0, 0.15))
        return cache[m]

    out = np.zeros((N, 2))
    pattern = [(0, 0), (2, 2), (3, 1), (4, 3), (6, 2), (8, 0), (10, 2), (11, 1), (12, 3), (14, 2)]
    for b in range(BARS):
        k = kind(b)
        if not (k in ("verse", "post", "break", "chorus") or (k == "outro" and b < 128)):
            continue
        c = chord_at(b)
        notes = [m + 24 for m in c.pad]
        for pos, idx in pattern:
            start = b * BAR + pos * S16
            vel = 0.9 if pos % 4 == 0 else 0.6
            if pos in (4, 12):  # 32 分の装飾
                add(out, pan(note(notes[idx - 1]), 0.6), start - S16 // 2, vel * 0.5)
            add(out, pan(note(notes[idx]), -0.6 + 0.4 * idx), start, vel)
    out = hp(out, 200.0) * sidechain(0.25, 0.5)
    wet = reverb(out, rt60=1.3, predelay=0.02, bright=0.5, lowcut=400.0, seed=27)
    return out + wet * db(-12)


def sparkle() -> np.ndarray:
    """チェレスタ（実音 C7）の駆け上がりを、8 小節の区切りの前に入れる。"""
    src = load("One Shots/Instrument/Mallets/Celeste C6.wav")
    out = np.zeros((N, 2))
    for b in range(7, BARS, 8):
        if kind(b) == "end":
            continue
        c = chord_at(b)
        notes = [m + 12 for m in c.arp] + [m + 24 for m in c.arp]
        for i, m in enumerate(notes):
            x = fade(repitch(src, m - 96)[: int(0.8 * SR)], 0, 0.3)
            add(out, pan(mono(x), -0.6 + 1.2 * i / (len(notes) - 1)),
                b * BAR + 12 * S16 + i * (S16 // 2), 0.5 + 0.5 * i / len(notes))
    out = hp(out, 600.0)
    wet = reverb(out, rt60=2.5, predelay=0.03, bright=0.6, lowcut=600.0, seed=28)
    return out + wet * db(-6)


# ================================================================ FX


def riser() -> np.ndarray:
    """サビ前のノイズの上昇音と、サビの頭からのダウンリフター。"""
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 300.0 * (35.0**p), q=2.0, mode="bp") * 2.0
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0, 0.01), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 9000.0 * (0.03**p), q=1.5, mode="lp")
        x *= ((1.0 - p) ** 2.5)[:, None] * level
        add(out, fade(x, 0.005, 0), start_bar * BAR)

    up(8, 2, 0.5, 30)
    up(31.75, 4, 1.0, 32)
    up(56, 2, 0.5, 34)
    up(64, 2, 0.5, 36)
    up(87.75, 8, 1.0, 38)
    up(120, 2, 0.5, 40)
    for b, lv, seed in ((32, 0.8, 50), (56, 0.6, 52), (88, 0.8, 54), (104, 0.6, 56)):
        down(b, 4, lv, seed)
    out = hp(out, 300.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=29)
    return out + wet * db(-9)


def impact() -> np.ndarray:
    """セクションの頭のクラッシュ、頭に向かうリバースシンバル、最後の一撃。"""
    crash = load("One Shots/Drums/Cymbal/Crash Soft Acoustic.wav")
    out = np.zeros((N, 2))
    for b, lv in ((8, 0.6), (32, 1.0), (40, 0.6), (48, 0.8), (64, 0.6), (88, 1.0), (96, 0.6),
                  (104, 1.0), (112, 0.6), (120, 0.8), (136, 1.0)):
        add(out, hp(crash, 400.0), b * BAR, lv * 0.6)
    n = 2 * BAR
    src = np.zeros((n, 2))
    add(src, hp(crash, 500.0), 0)
    src = src + reverb(src, rt60=2.0, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.4
    for b in (32, 56, 88, 136):
        add(out, rev, b * BAR - n)
    wet = reverb(out, rt60=2.5, predelay=0.0, bright=0.55, lowcut=400.0, seed=33)
    return out + wet * db(-10)


# ================================================================ ミックス


CHORUS = (32, 48)
VERSE = (8, 24)
BREAK = (56, 64)

TRACKS = [
    Part("Kick", kick, -13.0, CHORUS, 14, 4),
    Part("Snare", snare, -28.5, CHORUS, 15, 4),
    Part("Hats", hats, -24.5, CHORUS, 17, 4),
    Part("Tops", tops, -29.0, CHORUS, 16, 4),
    Part("Fills", fills, -23.0, (28, 32), 28, 8),
    Part("Bass", bass, -18.0, CHORUS, 9, 8),
    Part("Chords", chords, -18.0, CHORUS, 24, 8),
    Part("Piano", piano, -22.0, CHORUS, 18, 8),
    Part("Strings", strings, -25.0, CHORUS, 19, 8),
    Part("Lead", lead, -17.5, CHORUS, 12, 8),
    Part("Bells", bells, -18.0, (48, 56), 20, 8),
    Part("Pluck", pluck, -21.5, CHORUS, 21, 8),
    Part("Mallet", mallet, -21.5, VERSE, 22, 8),
    Part("Sparkle", sparkle, -26.0, (39, 40), 26, 8),
    Part("Riser", riser, -25.0, (28, 32), 41, 8),
    Part("Impact", impact, -33.0, CHORUS, 27, 8),
]
