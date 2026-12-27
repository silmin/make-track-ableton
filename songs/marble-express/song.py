"""「Marble Express」: 159 BPM / G マイナーのかわいいベースミュージック。

各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。

展開は、ドラムとベースのイントロ → グルーヴ → A メロ → ブレイク → ビルド → ドロップ → グルーヴ →
A メロ → ブレイク → ビルド → ドロップ → ドロップの後半 → グルーヴ → アウトロ。
頭と終わりの 16 小節ずつは、ドラムとベースが中心でメロディの薄い、つなぎしろ。

- ベースは G1 に居続けて 16 分で跳ねるサブベースが主役。中域のベースが 1 オクターブ上で重なり、
  ドロップではフィルターがうねるベースがメロディに答える。
- メロディは 16 分 1〜2 個ぶんの短い音。表拍から入る小節と裏拍から入る小節を交互に置き、
  小節の後半を空ける。フレーズの終わりではリズム隊が 1 拍黙る（HOLES）。
- 音色は、立ち上がりが速く減衰の短い音（矩形波のプラック、マリンバ、オルゴール、ベル）を細かく動かす。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, NamedTuple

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

TITLE = "Marble Express"
GRID = Grid(159, bars=136)
LIMITER = (5.8, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (48, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
INTRO, IGROOVE, VERSE1, BREAK1, BUILD1, DROP1, GROOVE = 0, 8, 16, 32, 40, 48, 64
VERSE2, BREAK2, BUILD2, DROP2, DOUT, OGROOVE, OUTRO = 72, 80, 88, 96, 112, 120, 128

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", INTRO, 8),
    ("Intro Groove", IGROOVE, 8),
    ("Verse 1", VERSE1, 16),
    ("Breakdown 1", BREAK1, 8),
    ("Build 1", BUILD1, 8),
    ("Drop 1", DROP1, 16),
    ("Groove", GROOVE, 8),
    ("Verse 2", VERSE2, 8),
    ("Breakdown 2", BREAK2, 8),
    ("Build 2", BUILD2, 8),
    ("Drop 2", DROP2, 16),
    ("Drop 2 Out", DOUT, 8),
    ("Outro Groove", OGROOVE, 8),
    ("Outro", OUTRO, 8),
    ("End", BARS, TAIL),
]

DROPS = set(bars((DROP1, GROOVE), (DROP2, OGROOVE)))  # ドロップ（Drop 2 Out を含む）
GROOVES = set(bars((IGROOVE, VERSE1), (GROOVE, VERSE2), (OGROOVE, OUTRO)))
THIN = set(bars((INTRO, IGROOVE), (OUTRO, BARS)))  # 頭と終わりの、音の薄い場面
VERSES = set(bars((VERSE1, BREAK1), (VERSE2, BREAK2)))
BREAKS = set(bars((BREAK1, BUILD1), (BREAK2, BUILD2)))
BUILDS = set(bars((BUILD1, DROP1), (BUILD2, DROP2)))
BUILD_HEAD = set(bars((BUILD1, BUILD1 + 4), (BUILD2, BUILD2 + 4)))  # ビルドの前半。キックが残る
PEDAL = DROPS | GROOVES | THIN  # ベースが G に居続ける場面

# リズム隊が黙る「抜き」: {小節: 黙り始める 16 分位置}。そこから小節の終わりまで空ける。
# ドロップの 4・12 小節目はリードの駆け上がりだけ、8 小節目はスネアのフィルだけが残る
HOLES = {b: 12 for b in (VERSE1 + 15, BUILD1 + 7, GROOVE + 7, VERSE2 + 7, BUILD2 + 7, DOUT + 7, OGROOVE + 7)}
HOLES |= {d + k: 12 for d in (DROP1, DROP2) for k in (3, 7, 11, 15)}
HOLES[IGROOVE + 7] = 8


def hole(bar: int) -> int:
    """その小節でリズム隊が黙り始める 16 分位置。抜きが無ければ 16。"""
    return HOLES.get(bar, 16)


def gap() -> np.ndarray:
    """抜きの間だけ 0 になるゲイン。残響をかける前の音に掛けて、余韻だけを残す。"""
    g = np.ones(N)
    ramp = int(0.004 * SR)
    for b, pos in HOLES.items():
        start = b * BAR + pos * S16
        g[start - ramp : start] = np.linspace(1.0, 0.0, ramp)
        g[start : (b + 1) * BAR] = 0.0
    return g[:, None]


# ================================================================ 書き方の道具

PITCH = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def note(name: str) -> int:
    """音名（"g4"、"bb4"、"f#5"）を MIDI ノートにする。c4 = 60。"""
    pc, rest = PITCH[name[0]], name[1:]
    while rest[0] in "b#":
        pc += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + pc


def cells(text: str) -> list[str]:
    """1 小節を 16 分のマス 16 個で書いた文字列を、マスの並びにする。"|" は見た目の区切り。"""
    out = text.replace("|", " ").split()
    assert len(out) == 16, text
    return out


def runs(text: str) -> list[tuple[int, int, str]]:
    """マスの並びを (16 分位置, 16 分での長さ, 記号) にする。"-" は前の音を伸ばし、"." は休み。"""
    row = cells(text)
    out = []
    for pos, c in enumerate(row):
        if c not in ".-":
            length = 1
            while pos + length < 16 and row[pos + length] == "-":
                length += 1
            out.append((pos, length, c))
    return out


def seq(*rows: str) -> list[tuple[int, int, int, int]]:
    """小節ごとの文字列を、メロディ (小節, 16 分位置, 16 分での長さ, MIDI ノート) にする。"""
    return [(b, pos, length, note(c)) for b, text in enumerate(rows) for pos, length, c in runs(text)]


def fig(text: str) -> list[tuple[int, int]]:
    """分散和音の 1 小節: (16 分位置, アルペジオの何番目の音か)。"." は休み。"""
    return [(pos, int(c)) for pos, c in enumerate(cells(text)) if c != "."]


# ================================================================ 和音


class Chord(NamedTuple):
    bass: int  # ベースのルート（サブベースの音域）
    pad: list[int]  # 和音の中心になる 4 音
    top: list[int]  # スーパーソウで上に重ねる音
    arp: list[int]  # アルペジオの 4 音（低い順）


CHORDS = {
    "Gm9": Chord(31, [55, 58, 62, 65], [69, 74], [67, 70, 74, 77]),
    "Ebmaj7": Chord(27, [55, 58, 63, 67], [70, 74], [67, 70, 75, 79]),
    "Bbadd9": Chord(34, [58, 60, 62, 65], [70, 74], [70, 72, 74, 77]),
    "F6": Chord(29, [57, 60, 62, 65], [69, 72], [69, 72, 74, 77]),
    "Dm7": Chord(26, [53, 57, 60, 62], [65, 69], [65, 69, 72, 74]),
    "Cm7": Chord(36, [55, 58, 60, 63], [67, 72], [67, 70, 72, 75]),
    "D7": Chord(38, [57, 60, 62, 66], [69, 72], [66, 69, 72, 74]),
}

PEDAL4 = ["Gm9", "Ebmaj7", "Bbadd9", "F6"]  # ベースは G のまま、上の和音だけが動く
VERSE_A = ["Ebmaj7", "F6", "Dm7", "Gm9", "Ebmaj7", "F6", "Gm9", "Bbadd9"]
VERSE_B = ["Ebmaj7", "F6", "Dm7", "Gm9", "Cm7", "D7", "Gm9", "Gm9"]
BREAK_A = ["Ebmaj7", "F6", "Gm9", "Bbadd9", "Ebmaj7", "F6", "Gm9", "D7"]
BREAK_B = PEDAL4 + ["Gm9", "Ebmaj7", "Bbadd9", "D7"]
BUILD8 = ["Ebmaj7", "F6", "Gm9", "Gm9", "Ebmaj7", "F6", "D7", "D7"]

# 1 小節に 1 つの和音
PROG = (
    PEDAL4 * 2  # Intro
    + PEDAL4 * 2  # Intro Groove
    + VERSE_A + VERSE_B  # Verse 1
    + BREAK_A  # Breakdown 1
    + BUILD8  # Build 1
    + PEDAL4 * 4  # Drop 1
    + PEDAL4 * 2  # Groove
    + VERSE_B  # Verse 2
    + BREAK_B  # Breakdown 2
    + BUILD8  # Build 2
    + PEDAL4 * 4  # Drop 2
    + PEDAL4 * 2  # Drop 2 Out
    + PEDAL4 * 2  # Outro Groove
    + PEDAL4 * 2  # Outro
)
assert len(PROG) == BARS


def chord(bar: int) -> Chord:
    """その小節の和音。曲の終わりは Gm9 で締める。"""
    return CHORDS[PROG[bar]] if bar < BARS else CHORDS["Gm9"]


# ================================================================ メロディ
# 1 小節を 16 分のマス 16 個で書く。音名はその位置で鳴り始め、"-" は伸ばし、"." は休み

# ドロップのフック（16 小節）。奇数小節は表拍から、偶数小節は 16 分の裏から入る。
# 偶数小節の後半は空けて、うねるベースか駆け上がりが答える
HOOK = seq(
    "g4 . bb4 - | . a4 bb4 - | d5 - . c5 | - bb4 . .",
    ". bb4 . g4 | . eb4 g4 - | . . . . | . . . .",
    "f4 . bb4 - | . a4 bb4 - | d5 - . c5 | - d5 . .",
    ". c5 . a4 | . f4 a4 - | . . . . | g4 a4 bb4 c5",
    "d5 . f5 - | . eb5 f5 - | g5 - . f5 | - d5 . .",
    ". d5 . bb4 | . g4 bb4 - | . . . . | . . . .",
    "f4 . bb4 - | . a4 bb4 - | d5 - . f5 | - g5 . a5",
    ". a5 . f5 | . c5 d5 - | - . . . | . . . .",
    "g4 . bb4 - | . a4 bb4 - | d5 - . c5 | - bb4 . .",
    ". bb4 . g4 | . eb4 g4 - | . . . . | . . . .",
    "f4 . bb4 - | . a4 bb4 - | d5 - . c5 | - d5 . .",
    ". c5 . a4 | . f4 a4 - | . . . . | g4 a4 bb4 c5",
    "d5 . f5 - | . eb5 f5 - | g5 - . f5 | - d5 . .",
    ". d5 . bb4 | . g4 bb4 - | . . . . | . . . .",
    "f4 . bb4 - | . a4 bb4 - | d5 - . f5 | - g5 . bb5",
    "a5 . g5 . | f5 . d5 f5 | g5 - - - | . . . .",
)

# A メロ（16 小節）。フックと同じく、表拍から入る小節と裏から入る小節を交互に置く
VERSE_MEL = seq(
    "g5 - . d5 | . f5 g5 - | . . bb4 . | d5 f5 . d5",
    ". c5 . a4 | . c5 d5 - | f5 - . c5 | . a4 c5 -",
    "f5 - . c5 | . d5 f5 - | . . a4 . | c5 d5 . c5",
    ". bb4 . g4 | . bb4 d5 - | . . . . | g4 a4 bb4 d5",
    "g5 - . d5 | . f5 g5 - | . . bb5 - | g5 f5 . d5",
    ". c5 . a4 | . c5 f5 - | a5 - . g5 | . f5 d5 -",
    "f5 - . d5 | . f5 g5 - | bb5 - . a5 | - g5 . .",
    ". f5 . d5 | . c5 d5 - | - - . . | . . . .",
    "g5 - . d5 | . f5 g5 - | . . bb4 . | d5 f5 . d5",
    ". c5 . a4 | . c5 d5 - | f5 - . c5 | . a4 c5 -",
    "f5 - . c5 | . d5 f5 - | . . a4 . | c5 d5 . c5",
    ". bb4 . g4 | . bb4 d5 - | g5 - . f5 | - d5 . bb4",
    "c5 - . g4 | . bb4 c5 - | . . eb5 - | d5 c5 . bb4",
    ". a4 . f#4 | . a4 c5 - | d5 - . f#5 | - a5 . .",
    "g5 - . d5 | . f5 g5 - | bb5 - a5 - | g5 - d5 -",
    "g5 - - - | . . . . | . . . . | . . . .",
)

# ブレイク 1（8 小節）。フックと同じ上がり下がりの形を、間を広く取って先に聴かせる
BREAK_MEL = seq(
    "d5 . . . | g5 . . . | f5 . g5 . | . . bb5 .",
    "a5 . . . | g5 . . . | . . f5 . | . . . .",
    "d5 . . . | f5 . . . | d5 . f5 . | . . a5 .",
    "g5 . . . | f5 . . . | . . d5 . | . . . .",
    "bb5 . . . | g5 . . . | f5 . g5 . | . . d6 .",
    "c6 . . . | a5 . . . | . . f5 . | a5 . . .",
    "bb5 . . a5 | . . g5 . | . f5 . . | d5 . f5 .",
    "d6 . . . | c6 . . . | a5 . . . | f#5 . . .",
)

# ブレイク 2（8 小節）。フックの前半を静かに鳴らし、最後の小節だけ D7 に合わせる
BREAK2_MEL = [n for n in HOOK if n[0] < 7] + [
    (7, pos, length, m) for _, pos, length, m in seq("c5 . a4 . | f#4 . a4 . | d5 - - - | . . . .")
]

# ビルド（8 小節）。同じ音の刻みを 1 小節ごとに上げ、低い音域から 2 オクターブ駆け上がる
BUILD_MEL = seq(
    "g4 . . g4 | . . g4 . | g4 . . g4 | . . bb4 .",
    "a4 . . a4 | . . a4 . | a4 . . a4 | . . c5 .",
    "bb4 . . bb4 | . . bb4 . | bb4 . . bb4 | . . d5 .",
    "d5 . bb4 . | g4 . d5 . | bb4 . g4 . | d5 f5 g5 bb5",
    "g5 . g5 g5 | . g5 . g5 | g5 . g5 g5 | . g5 bb5 .",
    "a5 . a5 a5 | . a5 . a5 | a5 . a5 a5 | . a5 c6 .",
    "d6 a5 f#5 a5 | d6 a5 f#5 a5 | d6 a5 f#5 a5 | d6 a5 f#5 a5",
    "d6 c6 a5 f#5 | d6 c6 a5 f#5 | d6 . . . | . . . .",
)

# グルーヴ（8 小節）。4 小節ごとに短い合いの手だけを入れる
LICK = seq(
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . d5 f5 | g5 . f5 d5",
    ". c5 . a4 | . c5 d5 - | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . f5 g5 | bb5 . a5 g5",
    ". f5 . d5 | . c5 d5 - | - . . . | . . . .",
)

# イントロとアウトロで鳴らす、フックの頭だけ（4 小節）
HINT = seq(
    "g5 . bb5 - | . . . . | d6 - . c6 | - bb5 . .",
    ". . . . | . . . . | . . . . | . . . .",
    "f5 . bb5 - | . . . . | d6 - . c6 | - d6 . .",
    ". . . . | . . . . | . . . . | . . . .",
)

Voice = Callable[[int, int], np.ndarray]  # (MIDI ノート, ノートオフまでのサンプル数) → 波形


def lay(out: np.ndarray, notes: list[tuple[int, int, int, int]], voice: Voice, start_bar: int,
        shift: int = 0, gain: float = 1.0, gate: float = 0.85) -> None:
    """メロディを start_bar から out に置く。"""
    for b, pos, length, m in notes:
        add(out, voice(m + shift, int(length * S16 * gate)), (start_bar + b) * BAR + pos * S16, gain)


# ================================================================ リズムの骨組み


def kick_steps(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。"""
    if bar in PEDAL or bar in BUILD_HEAD:
        steps = [0, 4, 8, 12]
    elif bar in VERSES:
        steps = [0, 7, 10] if bar % 2 == 0 else [0, 3, 10]
    else:
        steps = []
    return [s for s in steps if s < hole(bar)]


# (小節, 16 分位置)。最後の和音の頭でも 1 発鳴らす
KICKS = [(b, s) for b in range(BARS) for s in kick_steps(b)] + [(BARS, 0)]
KICK_BEATS = [b * 4 + s / 4 for b, s in KICKS]


def sidechain(depth: float, release: float = 0.5) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが G1 まで急降下するサイン波の胴鳴りに、909 のクリックを重ねた短いキック。"""
    n = int(0.26 * SR)
    t = np.arange(n) / SR
    freq = 49.0 + 115.0 * np.exp(-t / 0.035) + 480.0 * np.exp(-t / 0.006)
    body = saturate(sine(freq, n) * np.exp(-t / 0.10), 1.6)
    body = bell(body, 280.0, -4.0, 0.9)  # 箱鳴りする帯域を抑える
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 900.0)
    hit = body.copy()
    add(hit, click, 0, 0.7)
    hit = fade(hp(hit, 28.0), 0.0003, 0.04)
    out = np.zeros(N)
    for b, s in KICKS:
        # ドロップを際立たせるため、それ以外の場面では少し抑える
        level = db(-2.0) if b in THIN else db(-1.5) if b in VERSES else db(-1.0) if b in GROOVES | BUILDS else 1.0
        add(out, hit, b * BAR + s * S16, level)
    return stereo(out)


def snare() -> np.ndarray:
    """2・4 拍のスネア。ドロップは 909 のスネアにクラップを重ね、A メロは軽くして指を鳴らす音を足す。"""
    clap = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.26 * SR)], 0, 0.08)
    drum = fade(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.26 * SR)], 0, 0.1)
    snap = load("One Shots/Drums/Clap/Snap SP.wav")
    snap = snap[max(0, int(np.abs(snap).max(axis=1).argmax()) - int(0.003 * SR)) :]  # 鳴る瞬間を拍に合わせる
    full = drum.copy()
    add(full, clap, 0, 0.7)
    light = drum * 0.55
    add(light, snap, 0, 0.5)
    out = np.zeros((N, 2))
    for b in range(BARS):
        if b in DROPS or b in GROOVES:
            hit, level = full, 1.0
        elif b in VERSES:
            hit, level = light, 1.0
        elif b in BUILD_HEAD:
            hit, level = clap, 0.8
        elif INTRO + 4 <= b < IGROOVE or OUTRO <= b < OUTRO + 4:
            hit, level = light, 0.8
        else:
            continue
        for pos in (4, 12):
            if pos < hole(b):
                add(out, hit, b * BAR + pos * S16, level)
    wet = reverb(out, rt60=0.8, predelay=0.01, bright=0.6, lowcut=500.0, seed=11)
    return shelf(hp(out + wet * db(-12), 160.0), 5000.0, 4.0)  # 基準に合わせて high を足す


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.06 * SR)], 0, 0.03)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.15 * SR)], 0, 0.06)
    closed, opened = pan(mono(closed), 0.4), pan(mono(opened), -0.35)
    four = np.zeros((2 * BAR, 2))  # 4 つ打ちの場面: 裏拍にオープン、その間を 16 分のクローズで埋める
    two = np.zeros((2 * BAR, 2))  # A メロ、ビルド、頭と終わり: 8 分のクローズ
    for i in range(32):
        if i % 4 == 2:
            add(four, opened, i * S16, 0.7 * rng.uniform(0.92, 1.05))
        else:
            add(four, closed, i * S16 + int(rng.uniform(0, 0.002) * SR),
                [0.4, 0.2, 0.0, 0.26][i % 4] * rng.uniform(0.85, 1.1))
        if i % 2 == 0:
            add(two, closed, i * S16, [0.6, 0.35][(i // 2) % 2] * rng.uniform(0.85, 1.1))
        elif i % 8 == 7:
            add(two, closed, i * S16, 0.22 * rng.uniform(0.85, 1.1))
    add(two, opened, 30 * S16, 0.5)
    out = place(split(four), sorted(DROPS | GROOVES))
    out += place(split(two), sorted(VERSES | BUILD_HEAD | THIN)) * 0.85
    out = shelf(hp(out * gap(), 500.0), 9000.0, 3.0)
    return shelf(out, 6000.0, 4.0)  # 基準に合わせて high から上を足す


def perc() -> np.ndarray:
    """16 分のシェイカーとタンバリン、ウッドブロックとクラベスのコツコツした合いの手。"""
    rng = np.random.default_rng(3)
    shaker = pan(mono(load("One Shots/Drums/Shaker/Shaker 808 Reviv.wav")), 0.3)
    tamb = fade(load("One Shots/Drums/Tambourine/Tamb 707.aif"), 0, 0.03)
    clave = pan(mono(load("One Shots/Drums/Wood/Clave 808.aif")), 0.2)
    high = pan(mono(fade(load("One Shots/Drums/Wood/Wood Block High.aif")[: int(0.12 * SR)], 0, 0.04)), -0.45)
    low = pan(mono(fade(load("One Shots/Drums/Wood/Wood Block Low.aif")[: int(0.14 * SR)], 0, 0.04)), 0.45)

    shake = np.zeros((2 * BAR, 2))
    for i in range(32):
        add(shake, shaker, i * S16 + int(rng.uniform(0, 0.003) * SR),
            [0.9, 0.4, 0.7, 0.45][i % 4] * rng.uniform(0.85, 1.1))
    out = place(split(shake), sorted(DROPS)) * 0.5 + place(split(shake), sorted(GROOVES)) * 0.4

    # 2 小節でひと回りするウッドブロック: (16 分位置, 音, 強さ)
    blocks = [
        [(3, high, 0.38), (6, low, 0.32), (11, high, 0.32), (14, low, 0.38)],
        [(3, high, 0.38), (6, high, 0.28), (9, low, 0.32), (14, high, 0.32), (15, low, 0.38)],
    ]
    for b in range(BARS):
        if b in BREAKS:
            for pos in (4, 12):
                add(out, clave, b * BAR + pos * S16, 0.25)
        if b in GROOVES or b in VERSES or b in THIN:
            for pos, hit, vel in blocks[b % 2]:
                add(out, hit, b * BAR + pos * S16, vel)
        if DROP2 <= b < OGROOVE:  # 2 回目のドロップではタンバリンを足す
            for pos, vel in ((4, 0.5), (12, 0.5), (14, 0.3)):
                add(out, tamb, b * BAR + pos * S16, vel)
    out = shelf(hp(out * gap(), 400.0), 9000.0, 2.0)
    return shelf(out, 6000.0, 4.0)  # 基準に合わせて high から上を足す


def fills() -> np.ndarray:
    """ビルドのスネアロールと、フレーズ終わりのフィル。抜きの 1 拍を埋める。"""
    snare_hit = fade(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.2 * SR)], 0, 0.08)
    clap = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.16 * SR)], 0, 0.06)
    tom_hi = fade(load("One Shots/Drums/Tom/Tom 909 Hi.aif")[: int(0.26 * SR)], 0, 0.1)
    tom_mid = fade(load("One Shots/Drums/Tom/Tom 909 Mid.aif")[: int(0.28 * SR)], 0, 0.1)
    tom_low = fade(load("One Shots/Drums/Tom/Tom 909 Low.aif")[: int(0.32 * SR)], 0, 0.12)
    out = np.zeros((N, 2))

    def roll(start_bar: int) -> None:
        # 4 分 → 8 分 → 16 分と細かくしながら音量とピッチを上げ、最後の 1 拍は空ける
        for bar, div in enumerate((4, 8, 16, 16)):
            for i in range(div if bar < 3 else 12):
                pos = bar * 16 + i * 16 // div
                prog = pos / 64.0
                vel = (0.3 + 0.7 * prog**1.5) * (1.0 if i % 2 == 0 else 0.8)
                start = start_bar * BAR + pos * S16
                add(out, repitch(snare_hit, 4.0 * prog**2), start, vel)
                if prog > 0.5 and i % 2 == 0:
                    add(out, clap, start, vel * 0.5)

    def snare_fill(bar: int, positions: list[int]) -> None:
        for k, pos in enumerate(positions):
            vel = 0.45 + 0.5 * k / max(1, len(positions) - 1)
            add(out, snare_hit, bar * BAR + pos * S16, vel)

    def tom_fill(bar: int, long: bool = True) -> None:
        """高い音から低い音へ下りるタム。long は 2 拍、そうでなければ最後の 1 拍だけ。"""
        steps = [(8, tom_hi, -0.3), (10, tom_hi, -0.3), (11, tom_mid, 0.0)] if long else []
        steps += [(12, tom_hi, -0.3), (13, tom_mid, 0.0), (14, tom_low, 0.3), (15, tom_low, 0.3)]
        for pos, tom, p in steps:
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.6)

    roll(BUILD1 + 4)
    roll(BUILD2 + 4)
    snare_fill(IGROOVE - 1, [8, 10, 12, 13, 14, 15])
    tom_fill(VERSE1 - 1)
    snare_fill(VERSE1 - 1, [12, 14, 15])
    snare_fill(VERSE1 + 7, [14, 15])
    tom_fill(BREAK1 - 1, long=False)
    snare_fill(DROP1 + 7, [12, 13, 14, 15])
    tom_fill(VERSE2 - 1, long=False)
    snare_fill(VERSE2 - 1, [12, 14, 15])
    tom_fill(BREAK2 - 1, long=False)
    snare_fill(DROP2 + 7, [12, 13, 14, 15])
    tom_fill(OGROOVE - 1, long=False)
    snare_fill(OGROOVE - 1, [12, 14, 15])
    snare_fill(OUTRO - 1, [12, 13, 14, 15])
    snare_fill(BARS - 1, [8, 10, 12, 14])

    wet = reverb(out, rt60=1.0, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 160.0)


# ================================================================ ベース
# "r" はルート（サブと中域の両方）、"R" はサブだけ、"o" は中域だけが 2 オクターブ上ではじく音。
# 音名を書いたマスはその音。キックは 4 つ打ちなので、ベースは拍の手前の 16 分で跳ねて次のキックへつなぐ

# ドロップ（8 小節でひと回り）。2・6 小節目の後半は、うねるベースの下でサブを伸ばす
DROP_BASS = [
    "r - . r | . r . r | . . r r | . r . r",
    "r - . r | . . . r | R - - - | R - . r",
    "r - . r | . r . r | . . r r | . r . r",
    "r - . r | . r . r | . bb1 . c2 | . . . .",
    "r - . r | . r . r | . . r r | . r . r",
    "r - . r | . . . r | R - - - | R - . r",
    "r - . r | . r . r | . . r r | . . . r",
    "r - . r | . r . r | . f1 . d2 | . . . .",
]
# グルーヴ（4 小節でひと回り）。ドロップより間を空ける
GROOVE_BASS = [
    "r - . r | . r . r | . . r r | . . . r",
    "r - . r | . . . r | R - - - | - - . r",
    "r - . r | . r . r | . . r r | . . . r",
    "r - . r | . . . r | . bb1 . c2 | . d2 . f1",
]
# A メロ（2 小節でひと回り）。和音のルートを追い、シンコペーションするキックの手前で跳ねる
VERSE_BASS = [
    "r - . r | . . r . | . r . . | . r o r",
    "r - r . | r . o r | . r . . | . . r r",
]
BUILD_BASS = "r - . r | r - . r | r - . r | r - . r"
BREAK_BASS = "R - - - | - - - - | - - - - | - - . ."
# イントロ（8 小節）。拍の手前の 16 分を 1 つずつ増やしていく
INTRO_BASS = [
    "r - . . | . . . r | . . . . | . . . r",
    "r - . . | . . . r | . . . r | . . . .",
    "r - . . | . . . r | . . . . | . . . r",
    "r - . r | . . . r | . . . r | . . . r",
    "r - . r | . . . r | . . r r | . . . r",
    "r - . r | . r . r | . . . r | . . . r",
    "r - . r | . . . r | . . r r | . . . r",
    "r - . r | . r . r | . . r r | . . . r",
]
# アウトロ（8 小節）。イントロを逆にたどって数を減らす
OUTRO_BASS = [
    "r - . r | . r . r | . . r r | . . . r",
    "r - . r | . . . r | . . . r | . . . r",
    "r - . r | . r . r | . . r r | . . . r",
    "r - . r | . . . r | . . . r | . . . r",
    "r - . r | . . . r | . . . . | . . . r",
    "r - . . | . . . r | . . . . | . . . r",
    "r - . . | . . . r | . . . . | . . . r",
    "r - . . | . . . r | . . . . | . . . .",
]


def bass_bar(bar: int) -> list[tuple[int, int, int, float, str]]:
    """その小節のベース: (16 分位置, 16 分での長さ, サブの MIDI ノート, 強さ, 記号)。"""
    if bar in DROPS:
        text, level = DROP_BASS[bar % 8], 1.0
    elif bar in GROOVES:
        text, level = GROOVE_BASS[bar % 4], 0.9
    elif bar in VERSES:
        text, level = VERSE_BASS[bar % 2], 0.9
    elif bar in BUILD_HEAD:
        text, level = BUILD_BASS, 0.7 + 0.1 * (bar % 4)
    elif bar in BREAKS:
        text, level = BREAK_BASS, 0.5
    elif bar in THIN:
        text, level = (INTRO_BASS[bar] if bar < IGROOVE else OUTRO_BASS[bar - OUTRO]), 0.8
    else:
        return []
    root = 31 if bar in PEDAL else chord(bar).bass
    out = []
    for pos, length, c in runs(text):
        if pos >= hole(bar):
            continue
        m = root if c in "rRo" else note(c)
        vel = level * (1.0 if pos == 0 else 0.85 if c == "o" else 0.92)
        out.append((pos, min(length, hole(bar) - pos), m, vel, c))
    return out


@lru_cache(maxsize=None)
def sub_note(m: int, gate_n: int) -> np.ndarray:
    """サイン波のサブベース 1 音。位相は音の頭で 0 から始める。"""
    n = gate_n + int(0.012 * SR)
    return sine(midi_hz(m), n) * adsr(n, gate_n, 0.004, 0.3, 0.85, 0.008)


def sub() -> np.ndarray:
    """16 分で跳ねるサブベース。キックの瞬間だけ沈める。"""
    x = np.zeros(N)
    for bar in range(BARS):
        for pos, length, m, vel, c in bass_bar(bar):
            if c != "o":
                add(x, sub_note(m, int((length - 0.2) * S16)), bar * BAR + pos * S16, vel)
    n = 2 * BAR  # 最後の和音は伸ばして消える
    add(x, sine(midi_hz(31), n) * np.exp(-np.arange(n) / SR / 0.7), BARS * BAR)
    x = saturate(x * 0.9, 1.4)
    x = hp(lp(x, 200.0), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.85, release=0.3, curve=1.6)
    return stereo(x) * gap()


@lru_cache(maxsize=None)
def bass_note(m: int, gate_n: int, vel: float, pop: bool) -> np.ndarray:
    """フィルターがすばやく閉じる、はじくようなシンセベース。pop は高い音で、明るく短くする。

    基音は中央に置き、1 オクターブ上のノコギリ波だけを左右でわずかにずらして広げる。
    """
    n = gate_n + int(0.04 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    center = saw(f, n) * 0.7 + square(f, n, 0.1) * 0.4
    x = np.stack([center + saw(f * 2.008, n, 0.3) * 0.3, center + saw(f * 1.992, n, 0.7) * 0.3], axis=1)
    peak, decay = (3200.0, 0.05) if pop else (1700.0, 0.08)
    x = svf(x, 200.0 + peak * vel * np.exp(-t / decay), q=1.4, poles=4)
    return x * (adsr(n, gate_n, 0.002, 0.11, 0.5, 0.025) * vel)[:, None]


def bass() -> np.ndarray:
    """サブの 1 オクターブ上で同じ刻みを弾く中域のベース。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in BREAKS or bar in THIN:
            continue
        for pos, length, m, vel, c in bass_bar(bar):
            if c != "R":
                pop = c == "o"
                add(out, bass_note(m + (24 if pop else 12), int((length - 0.25) * S16), round(vel, 3), pop),
                    bar * BAR + pos * S16)
    out = saturate(hp(out, 70.0), 1.5)
    low = lp(out, 200.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    # グルーヴではこもらせ、ドロップで開く
    cutoff = automate([(0, 900), (VERSE1, 2400), (VERSE1 + 0.01, 6000), (GROOVE, 6000), (GROOVE + 0.01, 2400),
                       (VERSE2, 2400), (VERSE2 + 0.01, 6000), (OGROOVE, 6000), (OGROOVE + 0.01, 2400),
                       (OUTRO, 900), (BARS + TAIL, 900)], log=True)
    out = svf(out, cutoff, q=0.8)
    return out * sidechain(0.55, 0.4) * gap()


# うねるベース: {セクションの頭から数えた小節: [(16 分位置, 16 分での長さ, MIDI ノート, 1 拍あたりのうねりの回数)]}
WOBBLE_DROP = {
    1: [(8, 8, 43, 2)],
    5: [(8, 4, 43, 2), (12, 4, 46, 4)],
    9: [(8, 8, 43, 4)],
    13: [(8, 4, 46, 2), (12, 4, 50, 4)],
}
WOBBLE_GROOVE = {1: [(8, 8, 43, 2)], 5: [(8, 4, 43, 2), (12, 4, 46, 4)]}
WOBBLES = [(IGROOVE, {5: [(8, 8, 43, 2)]}), (DROP1, WOBBLE_DROP), (GROOVE, WOBBLE_GROOVE),
           (DROP2, WOBBLE_DROP), (DOUT, WOBBLE_GROOVE), (OGROOVE, WOBBLE_GROOVE)]


@lru_cache(maxsize=None)
def wobble_note(m: int, gate_n: int, rate: int) -> np.ndarray:
    """ローパスフィルターが拍に合わせて開閉するベース。rate は 1 拍あたりのうねりの回数。

    うねりは音の頭で閉じた状態から始まる。歪みはフィルターの手前で軽くかけるだけにして、
    フィルターの動きがそのまま聞こえるようにする。
    """
    n = gate_n + int(0.03 * SR)
    f = midi_hz(m)
    lfo = 0.5 - 0.5 * np.cos(2 * np.pi * rate * np.arange(n) / BEAT)
    cutoff = 220.0 * (3600.0 / 220.0) ** lfo

    def voice(cents: float, phase: float) -> np.ndarray:
        fr = f * 2.0 ** (cents / 1200.0)
        x = saw(fr, n, phase) * 0.6 + square(f, n, phase, 0.5) * 0.5 + saw(fr * 2.0, n, (phase + 0.3) % 1.0) * 0.25
        return svf(saturate(x, 1.3), cutoff, q=1.7, poles=4)

    x = np.stack([voice(6.0, 0.0), voice(-6.0, 0.37)], axis=1)
    return x * adsr(n, gate_n, 0.004, 0.2, 1.0, 0.02)[:, None]


def wobble() -> np.ndarray:
    """メロディが休む 2 拍に入る、うねるベース。どの音もうねりが 2 周以上入る長さで鳴らす。"""
    out = np.zeros((N, 2))
    for start, table in WOBBLES:
        for b, notes in table.items():
            for pos, length, m, rate in notes:
                add(out, wobble_note(m, length * S16, rate), (start + b) * BAR + pos * S16)
    out = hp(out, 90.0)  # 低い所はサブに任せる
    low = lp(out, 250.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    out = out * sidechain(0.5, 0.35)
    wet = reverb(out, rt60=0.9, predelay=0.01, bright=0.5, lowcut=400.0, seed=34)
    return out + wet * db(-18)


# ================================================================ 和音の楽器


@lru_cache(maxsize=None)
def stab(notes: tuple[int, ...], gate_n: int) -> np.ndarray:
    """スーパーソウの和音 1 発。左右それぞれに別のデチューンの層を置いて広げる。"""
    rng = np.random.default_rng(5000 + 7 * sum(notes) + gate_n % 97)
    n = gate_n + int(0.15 * SR)
    out = np.zeros((n, 2))
    for i, m in enumerate(notes):
        f = midi_hz(m)
        x = supersaw(f, n, rng, 24.0, 1.0) * 0.45
        x[:, 0] += supersaw(f, n, rng, 27.0, 0.0)[:, 0] * 0.9
        x[:, 1] += supersaw(f, n, rng, 21.0, 0.0)[:, 1] * 0.9
        out += x * (1.0 if i < 4 else 0.7)
    return out * adsr(n, gate_n, 0.006, 0.3, 0.75, 0.06)[:, None]


# 和音の刻み: (16 分位置, 16 分での長さ)
STAB_CALL = [(0, 2), (3, 2), (6, 2), (8, 2), (11, 2), (14, 2)]  # フックが鳴る小節
STAB_ANSWER = [(0, 2), (3, 2), (6, 2)]  # 後半をうねるベースに譲る小節
STAB_VERSE = [[(0, 2), (6, 2), (11, 2)], [(3, 2), (8, 2), (14, 2)]]  # 表から入る小節と裏から入る小節


def chords() -> np.ndarray:
    """スーパーソウの和音。ドロップと A メロでは短く刻み、ビルドでは伸ばしてフィルターを開く。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        c = chord(bar)
        notes = tuple(c.pad + c.top)
        if bar in DROPS:
            steps, level = (STAB_ANSWER if bar % 4 == 1 else STAB_CALL), 1.0
        elif bar in VERSES:
            steps, level = STAB_VERSE[bar % 2], 0.7
        elif bar in BUILDS:
            steps, level = [(0, 16)], 1.0
        else:
            continue
        for pos, length in steps:
            if pos < hole(bar):
                add(out, stab(notes, int(min(length, hole(bar) - pos) * S16 * 0.85)), bar * BAR + pos * S16, level)
    c = chord(BARS)
    add(out, stab(tuple(c.pad + c.top), 2 * BAR), BARS * BAR)
    cutoff = automate([(0, 5000), (BUILD1 - 0.01, 5000), (BUILD1, 500), (DROP1 - 0.25, 7000), (DROP1, 12000),
                       (GROOVE, 12000), (GROOVE + 0.01, 5000), (BUILD2 - 0.01, 5000), (BUILD2, 500),
                       (DROP2 - 0.25, 7500), (DROP2, 13000), (DOUT, 13000), (OGROOVE, 2500), (BARS, 2500),
                       (BARS + 0.01, 9000), (BARS + TAIL, 4000)], log=True)
    level = automate([(0, 1.0), (BUILD1 - 0.01, 1.0), (BUILD1, 0.35), (DROP1 - 0.25, 0.9), (DROP1, 1.0),
                      (BUILD2 - 0.01, 1.0), (BUILD2, 0.35), (DROP2 - 0.25, 0.9), (DROP2, 1.0), (BARS + TAIL, 1.0)])
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    out = hp(out, 200.0) * gap()
    out = out * sidechain(0.6, 0.45)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return shelf(out + wet * db(-14), 4000.0, 4.0)  # 基準に合わせて high を足す


PIANO_KEYS = [22, 25, 28, 31, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81,
              84, 87, 90, 92, 95, 98, 101, 104, 107]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@lru_cache(maxsize=None)
def piano_note(m: int, vel: float, length: int) -> np.ndarray:
    """Core Library のグランドピアノから一番近い音を選び、ピッチを合わせる。

    このサンプルは基音が 10 セントほど高いので、そのぶん下げる。
    """
    near = min(PIANO_KEYS, key=lambda k: abs(k - m))
    octave = near // 12 - 2  # Live の表記は C3 = 60
    name = NOTE_NAMES[near % 12] + (f" {-octave}" if octave < 0 else str(octave))
    src = load(f"Multisamples/Grand Piano/GrandPiano {name} f.aif")
    shift = m - near - 0.1
    x = repitch(src[: int(length * 2.0 ** (shift / 12.0)) + 4], shift)[:length]
    return fade(x, 0.0, min(0.08, len(x) / SR / 2)) * vel


def piano() -> np.ndarray:
    out = np.zeros((N, 2))

    def hit(bar: int, pos: int, ring: int, vel: float, notes: list[int]) -> None:
        """和音を 1 回弾く。低い音からわずかにずらして鳴らす。"""
        start = bar * BAR + pos * S16
        for i, m in enumerate(sorted(set(notes))):
            add(out, piano_note(m, round(vel, 2), ring * S16), start + i * int(0.004 * SR))

    for bar in range(BARS):
        c = chord(bar)
        left = [48 + c.bass % 12]
        if BREAK1 <= bar < BUILD1:  # 8 分の分散和音
            for i, m in enumerate(left + c.pad + [c.pad[2], c.pad[1], c.pad[2]]):
                hit(bar, i * 2, 6, 0.95 if i == 0 else 0.72, [m])
        elif BREAK2 <= bar < BUILD2:  # 3・3・2 の刻み
            for pos, ring, vel in ((0, 6, 0.95), (6, 6, 0.78), (12, 4, 0.84)):
                hit(bar, pos, ring, vel, (left if pos == 0 else []) + c.pad)
        elif bar in BUILDS:  # 8 分で和音を刻みながら強くしていく
            prog = (bar % 8) / 8.0
            for pos in range(0, min(16, hole(bar)), 2):
                vel = (0.45 + 0.5 * prog) * (1.0 if pos % 4 == 0 else 0.8)
                hit(bar, pos, 2, vel, (left if pos % 8 == 0 else []) + c.pad)
        elif VERSE1 + 8 <= bar < BREAK1 or bar in range(VERSE2, BREAK2):  # A メロの後半から合いの手
            for pos, ring, vel in ((0, 3, 0.9), (6, 3, 0.7), (11, 3, 0.75)):
                if pos < hole(bar):
                    hit(bar, pos, ring, vel, (left if pos == 0 else []) + c.pad)
    c = chord(BARS)
    hit(BARS, 0, 48, 0.9, [36 + c.bass % 12, 48 + c.bass % 12] + c.pad + c.top)

    out = hp(out, 90.0) * gap()
    out = out * sidechain(0.2, 0.4)
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.45, lowcut=300.0, seed=24)
    return shelf(out + wet * db(-14), 5000.0, 2.0)


@lru_cache(maxsize=None)
def pad_chord(notes: tuple[int, ...], n: int, gate_n: int) -> np.ndarray:
    rng = np.random.default_rng(1300 + sum(notes))
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += x + stereo(sine(f / 2.0, n)) * 0.5
    return out * adsr(n, gate_n, 0.35, 1.0, 0.9, 0.45)[:, None]


def pad() -> np.ndarray:
    """静かな場面を埋めるやわらかいパッド。"""
    n = BAR + int(1.0 * SR)
    out = np.zeros((N, 2))
    for bar in range(BARS):
        level = (0.8 if bar in THIN else 0.4 if bar in VERSES else 1.0 if bar in BREAKS
                 else 0.8 if bar in BUILDS else 0.0)
        if level:
            add(out, pad_chord(tuple(chord(bar).pad), n, BAR), bar * BAR, level)
    add(out, pad_chord(tuple(chord(BARS).pad), 3 * BAR, int(1.5 * BAR)), BARS * BAR, 0.9)
    lfo = 1.0 + 0.2 * np.sin(2 * np.pi * np.arange(N) / (8 * BAR))
    out = svf(out, 2200.0 * lfo, q=0.8, poles=4)
    out = hp(out, 180.0) * gap()
    low = lp(out, 300.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    wet = reverb(out, rt60=3.0, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


def choir() -> np.ndarray:
    """Core Library のクワイア（実音 C5）をピッチを変えて和音にする。2 回目のブレイクからドロップを支える。"""
    src = load("One Shots/Vocal/Vocal Choir Pure C4.wav")[int(0.15 * SR) :]
    n = BAR + int(0.6 * SR)
    env = adsr(n, BAR, 0.25, 1.0, 1.0, 0.3)[:, None]
    out = np.zeros((N, 2))
    for bar in range(BREAK2, OGROOVE):
        if bar in BUILDS:
            continue
        for i, m in enumerate(chord(bar).pad[1:]):
            add(out, repitch(src, m + 12 - 72)[:n] * env, bar * BAR, 1.0 if i == 2 else 0.8)
    level = automate([(0, 0.0), (BREAK2, 0.0), (BREAK2 + 2, 0.8), (BUILD2, 1.0), (DROP2, 0.6), (DOUT, 0.6),
                      (OGROOVE, 0.0), (BARS + TAIL, 0.0)])
    out = hp(out * level[:, None], 300.0) * gap()
    out = out * sidechain(0.5, 0.5)
    wet = reverb(out, rt60=3.0, predelay=0.03, bright=0.45, lowcut=400.0, seed=27)
    return shelf(out * db(-3) + wet * db(-6), 8000.0, -2.0)


# ================================================================ コロコロした音


@lru_cache(maxsize=None)
def pluck_note(m: int, vel: float) -> np.ndarray:
    """矩形波の短いプラック。頭に小さなクリックを付ける。"""
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = square(f, n, 0.0, 0.5) * 0.7 + square(f * 2.0, n, 0.0, 0.25) * 0.3
    x = svf(x, 900.0 + 7000.0 * vel * np.exp(-t / 0.05), q=1.2)
    click = hp(noise(n, 71)[:, 0], 3000.0) * np.exp(-t / 0.0015) * 0.3
    return (x * np.minimum(1.0, t / 0.001) * np.exp(-t / 0.07) + click) * vel


ARP16 = fig("0 2 1 2 | 3 2 1 2 | 0 2 1 2 | 3 2 1 3")  # ドロップとビルド: 16 分で埋める
# グルーヴ（2 小節でひと回り）。16 分 2 つと休み 1 つを繰り返し、2 小節目の終わりを空ける
PLUCK_FIG = [fig("0 . 2 3 | . 2 1 . | 3 2 . 1 | 2 . 3 2"), fig(". 1 2 . | 3 2 . 1 | 2 . 3 2 | . 1 . .")]
# 頭と終わり（2 小節でひと回り）
PLUCK_THIN = [fig("0 . . 1 | 2 . 3 . | . 2 . 1 | 3 . 2 ."), fig("0 . . 2 | 3 . 2 . | . 1 . 2 | . . . .")]
TRESILLO = fig("0 . . 1 | . . 2 . | 3 . . 2 | . . 1 .")  # A メロの後半: 間を空けた合いの手


def pluck() -> np.ndarray:
    """1 オクターブ上で転がるアルペジオ。1 音ごとに左右へ振り分ける。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in DROPS or bar in BUILDS:
            steps, level = ARP16, (0.5 + 0.06 * (bar % 8) if bar in BUILDS else 0.8)
        elif bar in GROOVES:
            steps, level = PLUCK_FIG[bar % 2], 1.0
        elif bar in THIN:
            steps, level = PLUCK_THIN[bar % 2], 0.9
        elif VERSE1 + 8 <= bar < BREAK1 or bar in range(VERSE2, BREAK2):
            steps, level = TRESILLO, 0.6
        else:
            continue
        arp = chord(bar).arp
        for pos, i in steps:
            if pos < hole(bar):
                vel = 1.0 if pos % 4 in (0, 3) else 0.85
                add(out, pan(pluck_note(arp[i] + 12, vel), 0.8 if pos % 2 else -0.8), bar * BAR + pos * S16, level)
    cutoff = automate([(0, 900), (IGROOVE, 3000), (IGROOVE + 0.01, 8000), (BUILD1 - 0.01, 8000), (BUILD1, 1500),
                       (DROP1 - 0.25, 7000), (DROP1, 9000), (BUILD2 - 0.01, 9000), (BUILD2, 1500),
                       (DROP2 - 0.25, 7000), (DROP2, 9000), (OUTRO, 9000), (BARS, 1200), (BARS + TAIL, 1200)],
                      log=True)
    out = svf(out, cutoff, q=0.9)
    out = hp(out, 300.0) * gap()
    out = out * sidechain(0.35, 0.45)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.3, 4500.0) * db(-14)
    wet = reverb(out, rt60=1.4, predelay=0.02, bright=0.45, lowcut=400.0, seed=23)
    return shelf(out + wet * db(-14), 4000.0, 4.0)  # 基準に合わせて high を足す


@lru_cache(maxsize=None)
def marimba_note(m: int, vel: float) -> np.ndarray:
    """サイン波の基音と 4 倍・9 倍付近の倍音に、マレットが当たる音を足したマリンバ。"""
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = sine(f, n) * np.exp(-t / 0.15) + 0.3 * sine(4.0 * f, n) * np.exp(-t / 0.04)
    x += 0.1 * sine(9.2 * f, n) * np.exp(-t / 0.012)
    knock = hp(noise(n, 77)[:, 0], 1800.0) * np.exp(-t / 0.003) * 0.25
    return fade((x + knock) * np.minimum(1.0, t / 0.0008), 0.0, 0.05) * vel


# グルーヴ（2 小節でひと回り）。プラックが休む 16 分を埋めて、2 つの音色で 16 分をつなぐ
MARIMBA_FIG = [fig(". 1 . . | 2 . . 3 | . . 2 . | . 1 . ."), fig("3 . . 2 | . . 1 . | . 3 . . | 2 . 1 2")]
# A メロ（2 小節でひと回り）。メロディの下で転がり続ける
MARIMBA_ROLL = [fig("0 2 1 2 | . 2 1 3 | 0 2 . 2 | 3 2 1 ."), fig(". 2 1 2 | 0 . 1 3 | . 2 1 2 | 3 . 1 2")]
MARIMBA_BREAK = fig("0 . 1 2 | . . 3 . | 2 . 1 2 | . . 3 .")  # ブレイク: ゆっくりした分散和音


def marimba() -> np.ndarray:
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in VERSES:
            steps, level = MARIMBA_ROLL[bar % 2], 0.9
        elif bar in GROOVES and bar >= IGROOVE + 4:
            steps, level = MARIMBA_FIG[bar % 2], 1.0
        elif BREAK1 + 4 <= bar < BUILD1 or bar in range(BREAK2, BUILD2):
            steps, level = MARIMBA_BREAK, 0.8
        else:
            continue
        arp = chord(bar).arp
        for pos, i in steps:
            if pos < hole(bar):
                note_ = marimba_note(arp[i] + 12, 1.0 if pos % 4 == 0 else 0.85)
                add(out, pan(note_, 0.6 if (pos // 2) % 2 else -0.6), bar * BAR + pos * S16, level)
    out = hp(out, 220.0) * gap()
    out = out * sidechain(0.25, 0.4)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.5, lowcut=400.0, seed=31)
    return shelf(out + wet * db(-15), 4000.0, 4.0)  # 基準に合わせて high を足す


@lru_cache(maxsize=None)
def musicbox_note(m: int, gate_n: int) -> np.ndarray:
    """Core Library のオルゴール（実音は MIDI 84）のピッチを変えて鳴らす。"""
    src = load("One Shots/Instrument/Mallets/Music Box C4.aif")
    shift = m - 84
    n = gate_n + int(0.5 * SR)  # 弾いたあとも響かせる
    x = repitch(src[: int(n * 2.0 ** (shift / 12.0)) + 4], shift)[:n]
    return fade(x, 0.0, 0.15)


def musicbox() -> np.ndarray:
    """ブレイクのメロディと、イントロとアウトロで鳴るフックの頭。"""
    out = np.zeros((N, 2))
    lay(out, HINT, musicbox_note, INTRO + 4, gain=0.7)
    lay(out, BREAK_MEL, musicbox_note, BREAK1)
    lay(out, BREAK2_MEL, musicbox_note, BREAK2, shift=12)
    lay(out, HINT, musicbox_note, OUTRO, gain=0.7)
    for i, m in enumerate(chord(BARS).arp):  # 最後の和音を下から転がす
        add(out, musicbox_note(m + 12, 8 * S16), BARS * BAR + i * S16, 0.6)
    out = hp(out, 400.0)
    out = out + delay(out, 3 * S16 / SR, 0.35, 6000.0) * db(-13)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=32)
    return shelf(out + wet * db(-10), 5000.0, 4.0)  # 基準に合わせて high から上を足す


@lru_cache(maxsize=None)
def bell_note(m: int, gate_n: int) -> np.ndarray:
    """FM で作る鉄琴のようなベル。高い音ほど変調を浅くして折り返し雑音を避ける。"""
    f = midi_hz(m)
    n = gate_n + int(0.6 * SR)
    t = np.arange(n) / SR
    depth = min(1.0, 1500.0 / f)
    mod = np.sin(2 * np.pi * f * 2.0 * t) * (2.2 * np.exp(-t / 0.22) + 0.25) * depth
    x = np.sin(2 * np.pi * f * t + mod)
    x += 0.25 * np.sin(2 * np.pi * f * 4.0 * t) * np.exp(-t / 0.07) * depth
    x *= np.minimum(1.0, t / 0.003) * np.exp(-t / 0.45)
    return pan(x, ((m * 37) % 11 - 5) / 20.0)  # 音ごとに少しずつ定位をずらす


# A メロの合いの手: メロディが休む 16 分に和音の音を転がす。(16 分位置, アルペジオの何番目の音か)
CASCADES = [[(7, 3), (8, 2), (9, 1)], [(9, 1), (10, 2), (15, 3)]]


def bells() -> np.ndarray:
    """メロディの合いの手と、フックの 1 オクターブ上の重ね。"""
    out = np.zeros((N, 2))
    for bar in bars((VERSE1 + 8, BREAK1), (VERSE2, BREAK2)):
        for pos, i in CASCADES[bar % 2]:
            if pos < hole(bar):
                add(out, bell_note(chord(bar).arp[i] + 12, S16), bar * BAR + pos * S16, 0.6)
    for bar in (BREAK2 + 1, BREAK2 + 5):  # フックが空けた後半に、8 分で下りる合いの手
        for pos, i in ((8, 3), (10, 2), (12, 1), (14, 2)):
            add(out, bell_note(chord(bar).arp[i] + 12, 2 * S16), bar * BAR + pos * S16, 0.5)
    lay(out, [n for n in BREAK_MEL if n[0] >= 4], bell_note, BREAK1, shift=12, gain=0.5)
    lay(out, [n for n in HOOK if n[0] >= 8], bell_note, DROP1, shift=12, gain=0.5)
    lay(out, HOOK, bell_note, DROP2, shift=12, gain=0.7)
    for i, m in enumerate(chord(BARS).arp):
        add(out, bell_note(m + 24, 8 * S16), BARS * BAR + (i + 4) * S16, 0.5)
    out = hp(out, 500.0)
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0) * db(-12)
    wet = reverb(out, rt60=2.2, predelay=0.03, bright=0.5, lowcut=400.0, seed=25)
    return shelf(out + wet * db(-10), 4000.0, 4.0)  # 基準に合わせて high を足す


# ================================================================ メロディの楽器


@lru_cache(maxsize=None)
def lead_note(m: int, gate_n: int) -> np.ndarray:
    """左右でピッチをずらしたパルス波のリード。音の頭を下からしゃくり上げる。"""
    n = gate_n + int(0.10 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m) * 2.0 ** (-90.0 * np.exp(-t / 0.014) / 1200.0)

    def pulse(cents_off: float, phase: float) -> np.ndarray:
        fr = f * 2.0 ** (cents_off / 1200.0)
        return (saw(fr, n, phase) - saw(fr, n, (phase + 0.5) % 1.0)) * 0.5

    center = saw(f, n, 0.25) * 0.5 + sine(f * 2.0, n) * 0.3 * np.exp(-t / 0.09)
    x = np.stack([pulse(8.0, 0.0) + center, pulse(-8.0, 0.5) + center], axis=1)
    x = svf(x, 3200.0 + 7000.0 * np.exp(-t / 0.10), q=0.9)
    return x * adsr(n, gate_n, 0.003, 0.16, 0.72, 0.04)[:, None]


def lead() -> np.ndarray:
    """ドロップのフックとビルドの刻み。2 回目のドロップの後半は 1 オクターブ上を重ねる。"""
    out = np.zeros((N, 2))
    lay(out, BUILD_MEL, lead_note, BUILD1, gain=0.8)
    lay(out, HOOK, lead_note, DROP1)
    lay(out, BUILD_MEL, lead_note, BUILD2, gain=0.8)
    lay(out, HOOK, lead_note, DROP2)
    lay(out, [n for n in HOOK if n[0] >= 8], lead_note, DROP2, shift=12, gain=0.4)
    # ビルドではこもった音から開いていく
    cutoff = automate([(0, 16000), (BUILD1 - 0.01, 16000), (BUILD1, 1800), (DROP1 - 0.25, 9000), (DROP1, 16000),
                       (BUILD2 - 0.01, 16000), (BUILD2, 1800), (DROP2 - 0.25, 9000), (DROP2, 16000),
                       (BARS + TAIL, 16000)], log=True)
    out = svf(out, cutoff, q=0.8)
    out = hp(out, 250.0)
    out = out * sidechain(0.3, 0.45)
    out = soft_clip(out, 0.7 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.3, 5000.0) * db(-15)
    wet = reverb(out, rt60=1.6, predelay=0.03, bright=0.5, lowcut=400.0, seed=22)
    out = shelf(out + wet * db(-13), 9000.0, 1.5)
    return shelf(out, 4500.0, 4.0)  # 基準に合わせて high を足す


@lru_cache(maxsize=None)
def chip_note(m: int, gate_n: int) -> np.ndarray:
    """細い矩形波。ゲーム機のようなリード。左右でデューティ比とピッチをわずかに変えて広げる。"""
    n = gate_n + int(0.05 * SR)
    f = midi_hz(m)
    x = np.stack([square(f * 2.0 ** (3.0 / 1200.0), n, 0.0, 0.25),
                  square(f * 2.0 ** (-3.0 / 1200.0), n, 0.0, 0.31)], axis=1)
    return svf(x, 9000.0, q=0.7) * adsr(n, gate_n, 0.002, 0.08, 0.6, 0.03)[:, None]


def chip() -> np.ndarray:
    """A メロのメロディと、グルーヴの合いの手。"""
    out = np.zeros((N, 2))
    lay(out, VERSE_MEL, chip_note, VERSE1)
    lay(out, [(b - 8, pos, length, m) for b, pos, length, m in VERSE_MEL if b >= 8], chip_note, VERSE2)
    lay(out, LICK, chip_note, GROOVE, gain=0.9)
    lay(out, LICK, chip_note, DOUT, gain=0.9)
    out = hp(out, 350.0)
    out = out * sidechain(0.25, 0.4)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.3, 5000.0) * db(-14)
    wet = reverb(out, rt60=1.2, predelay=0.02, bright=0.5, lowcut=400.0, seed=33)
    return shelf(out + wet * db(-15), 4500.0, 4.0)  # 基準に合わせて high を足す


# ================================================================ FX


def riser() -> np.ndarray:
    """ノイズと上昇音のライザー、セクションの頭から落ちていくダウンリフター。"""
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tone: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 250.0 * (48.0**p), q=2.5, mode="bp") * 2.0
        x += svf(noise(n, seed + 1), 400.0 * (30.0**p), q=0.8, mode="hp") * 0.25 * p[:, None]
        if tone:
            f = 196.0 * 4.0**p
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

    up(IGROOVE, 2, 0.5, 30, False)
    up(VERSE1, 1, 0.35, 32, False)
    up(BREAK1, 1, 0.4, 34, False)
    up(DROP1 - 0.25, 3.75, 1.0, 36, True)
    up(GROOVE, 1, 0.35, 38, False)
    up(VERSE2, 1, 0.35, 40, False)
    up(BREAK2, 1, 0.4, 42, False)
    up(DROP2 - 0.25, 3.75, 1.1, 44, True)
    up(DOUT, 1, 0.35, 46, False)
    up(OGROOVE, 2, 0.5, 48, False)
    up(OUTRO, 1, 0.4, 60, False)
    for b, lv, seed in ((BREAK1, 0.6, 50), (DROP1, 0.8, 52), (BREAK2, 0.6, 54), (DROP2, 0.8, 56), (OUTRO, 0.6, 58)):
        down(b, 3, lv, seed)
    out = hp(out, 220.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return out + wet * db(-9)


def crash() -> np.ndarray:
    """セクションの頭のクラッシュとインパクト、頭に向かうリバースシンバル。"""
    cymbal = load("One Shots/Drums/Cymbal/Crash 909.aif")
    slam = load("One Shots/FX/Impact Slam.wav")[: int(2.5 * SR)]
    dry = np.zeros((N, 2))
    for b, lv in ((IGROOVE, 0.7), (VERSE1, 0.5), (VERSE1 + 8, 0.35), (DROP1, 1.0), (DROP1 + 8, 0.5), (GROOVE, 0.6),
                  (VERSE2, 0.5), (DROP2, 1.0), (DROP2 + 8, 0.5), (DOUT, 0.7), (OGROOVE, 0.6), (OUTRO, 0.5),
                  (BARS, 1.0)):
        add(dry, hp(cymbal, 400.0), b * BAR, lv * 0.6)
    # キックと重なる所は低域を削り、ブレイクの頭は低域ごと鳴らす
    for b, lv, cut in ((BREAK1, 0.5, 35.0), (DROP1, 0.8, 140.0), (BREAK2, 0.5, 35.0), (DROP2, 0.9, 140.0),
                       (BARS, 1.0, 140.0)):
        add(dry, fade(hp(slam, cut), 0, 0.5), b * BAR, lv * 0.7)
    for b in (BREAK1, BREAK2):  # 低い「ドーン」
        n = int(2.0 * SR)
        t = np.arange(n) / SR
        boom = sine(38.0 + 50.0 * np.exp(-t / 0.12), n) * np.exp(-t / 0.5)
        add(dry, stereo(fade(boom, 0.002, 0.3)), b * BAR, 0.4)
    wet = reverb(dry, rt60=2.6, predelay=0.0, bright=0.55, lowcut=300.0, seed=29)
    out = dry + wet * db(-8)
    # リバース: 残響つきのクラッシュを逆再生して、セクションの頭で終わらせる
    n = 2 * BAR
    src = np.zeros((n, 2))
    add(src, hp(cymbal, 500.0), 0)
    src = src + reverb(src, rt60=2.5, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.45
    for b in (IGROOVE, BREAK1, DROP1, GROOVE, BREAK2, DROP2, DOUT, OUTRO, BARS):
        add(out, rev, b * BAR - n)
    return out


# ================================================================ ミックス


DROP = (DROP1, DROP1 + 16)
VERSE = (VERSE1, VERSE1 + 16)
BREAK = (BREAK1, BUILD1)
ROLL = (BUILD1 + 4, DROP1)

TRACKS = [
    Part("Kick", kick, -14.0, DROP, 14, 4),
    Part("Snare", snare, -26.0, DROP, 15, 4),
    Part("Hats", hats, -24.5, DROP, 17, 4),
    Part("Perc", perc, -28.0, DROP, 16, 4),
    Part("Fills", fills, -24.0, ROLL, 28, 8),
    Part("Sub", sub, -18.0, DROP, 9, 8),
    Part("Bass", bass, -18.0, DROP, 22, 8),
    Part("Wobble", wobble, -25.0, DROP, 10, 8),
    Part("Chords", chords, -18.0, DROP, 24, 8),
    Part("Piano", piano, -21.5, BREAK, 18, 8),
    Part("Pad", pad, -25.0, BREAK, 19, 8),
    Part("Pluck", pluck, -18.5, DROP, 21, 8),
    Part("Marimba", marimba, -22.0, (GROOVE, VERSE2), 23, 8),
    Part("MusicBox", musicbox, -19.0, BREAK, 25, 8),
    Part("Bell", bells, -21.0, (DROP2, DROP2 + 16), 20, 8),
    Part("Lead", lead, -17.5, DROP, 12, 8),
    Part("Chip", chip, -19.0, VERSE, 13, 8),
    Part("Choir", choir, -24.0, (DROP2, DROP2 + 16), 26, 8),
    Part("Riser", riser, -26.0, ROLL, 41, 8),
    Part("Crash", crash, -36.0, DROP, 27, 8),
]
