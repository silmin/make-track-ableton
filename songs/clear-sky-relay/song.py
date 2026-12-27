"""「Clear Sky Relay」: 168 BPM / C メジャー（2 回目のサビから D メジャー）のかわいいエレクトロポップ。

各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。

展開は、静かなイントロ → フック → A メロ → ブレイク → ビルド → サビ → グルーヴ → A メロ →
ブレイク → ビルド → サビ（全音上）→ フックの再現 → アウトロ。
音色は、立ち上がりが速く減衰の短い音（オルゴール、マリンバ、ベル、矩形波のプラック）を細かく動かす。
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

TITLE = "Clear Sky Relay"
GRID = Grid(168, bars=136)
LIMITER = (6.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (48, 16)  # Live のループ範囲 (開始小節, 小節数)。サビ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
INTRO, HOOK, VERSE1, BREAK1, BUILD1, CHO1, GROOVE = 0, 8, 16, 32, 40, 48, 64
VERSE2, BREAK2, BUILD2, CHO2, OUT, OUTRO = 72, 80, 88, 96, 112, 128

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", INTRO, 8),
    ("Hook", HOOK, 8),
    ("Verse 1", VERSE1, 16),
    ("Breakdown 1", BREAK1, 8),
    ("Build 1", BUILD1, 8),
    ("Chorus 1", CHO1, 16),
    ("Groove", GROOVE, 8),
    ("Verse 2", VERSE2, 8),
    ("Breakdown 2", BREAK2, 8),
    ("Build 2", BUILD2, 8),
    ("Chorus 2", CHO2, 16),
    ("Hook Out", OUT, 16),
    ("Outro", OUTRO, 8),
    ("End", BARS, TAIL),
]

FULL = set(bars((HOOK, VERSE1), (CHO1, VERSE2), (CHO2, OUTRO)))  # 4 つ打ちで全体が鳴る場面
VERSES = set(bars((VERSE1, BREAK1), (VERSE2, BREAK2)))
BREAKS = set(bars((BREAK1, BUILD1), (BREAK2, BUILD2)))
BUILDS = set(bars((BUILD1, CHO1), (BUILD2, CHO2)))
ROLLS = set(bars((BUILD1 + 4, CHO1), (BUILD2 + 4, CHO2)))  # スネアロールの小節
OUTRO_BEAT = set(bars((OUTRO, OUTRO + 4)))  # アウトロの前半だけビートが残る
GAP_BARS = (CHO1 - 1, CHO2 - 1)  # サビ直前の小節。最後の 1 拍を空ける


# ================================================================ 和音


class Chord(NamedTuple):
    bass: int  # ベースのルート
    alt: int  # ベースが動くときに使う、和音の別の音
    pad: list[int]  # 和音の中心になる 4 音
    top: list[int]  # スーパーソウで上に重ねる音
    arp: list[int]  # アルペジオの 4 音（低い順）


_F = ([57, 60, 64, 69], [72, 76], [69, 72, 77, 81])
_G = ([55, 59, 62, 67], [71, 74], [67, 71, 74, 79])
_C = ([55, 60, 64, 67], [72, 76], [67, 72, 76, 79])

# C メジャーでの和音。2 回目のサビからは key() のぶんだけ全体を上げる
CHORDS = {
    "F": Chord(41, 48, *_F),
    "G": Chord(43, 50, *_G),
    "Em": Chord(40, 47, [55, 59, 62, 64], [71, 76], [67, 71, 76, 79]),
    "Am": Chord(45, 52, [57, 60, 64, 67], [72, 76], [69, 72, 76, 81]),
    "C": Chord(36, 43, *_C),
    "C7": Chord(36, 43, [58, 60, 64, 67], [72, 76], [70, 72, 76, 79]),
    "E7": Chord(40, 47, [56, 59, 62, 64], [71, 76], [68, 71, 74, 76]),
    "Dm": Chord(38, 45, [57, 60, 62, 65], [72, 77], [69, 72, 74, 77]),
    "A": Chord(45, 52, [57, 61, 64, 69], [73, 76], [69, 73, 76, 81]),
    "C^": Chord(48, 43, *_C),  # ベースが 1 オクターブ高い C。下がっていくベースラインの出発点
    "G/B": Chord(47, 50, *_G),
    "C/E": Chord(40, 43, *_C),
}

HOOK8 = ["F", "G", "Em", "Am", "F", "G", "C", "C"]
VERSE8 = ["C^", "G/B", "Am", "Em", "F", "C/E", "Dm", "G"]
CHO16 = HOOK8[:7] + ["C7", "F", "G", "E7", "Am", "Dm", "G", "C", "C"]

# 1 小節に 1 つの和音
PROG = (
    ["F", "G", "Em", "Am"] * 2  # Intro
    + HOOK8  # Hook
    + VERSE8 * 2  # Verse 1
    + ["Am", "Em", "F", "C", "Am", "Em", "F", "G"]  # Breakdown 1
    + ["Dm", "Em", "F", "G"] * 2  # Build 1
    + CHO16  # Chorus 1
    + HOOK8  # Groove
    + VERSE8  # Verse 2
    + HOOK8  # Breakdown 2
    + ["Dm", "Em", "F", "G", "Dm", "Em", "G", "A"]  # Build 2。最後の A から D メジャーへ移る
    + CHO16  # Chorus 2
    + HOOK8 * 2  # Hook Out
    + HOOK8  # Outro
)
assert len(PROG) == BARS


def key(bar: int) -> int:
    """その小節の移調（半音）。2 回目のサビからは全音上の D メジャー。"""
    return 2 if bar >= CHO2 else 0


def chord(bar: int) -> Chord:
    return CHORDS[PROG[min(bar, BARS - 1)]]


# ================================================================ メロディ
# (小節, 16 分位置, 16 分での長さ, MIDI ノート)。小節はセクションの頭から数える


def run(bar: int, notes: list[int]) -> list[tuple[int, int, int, int]]:
    """16 分音符で並べた駆け上がり・駆け下り。"""
    return [(bar, i, 1, m) for i, m in enumerate(notes)]


# フック（8 小節）。イントロ後とサビの後に出る、曲の顔になるフレーズ
HOOK_HEAD = [
    (0, 0, 2, 76), (0, 2, 2, 79), (0, 4, 2, 81), (0, 6, 4, 84), (0, 10, 2, 81), (0, 12, 2, 79), (0, 14, 2, 81),
    (1, 0, 4, 79), (1, 4, 2, 76), (1, 6, 2, 74), (1, 8, 2, 76), (1, 10, 4, 79), (1, 14, 2, 83),
    (2, 0, 3, 83), (2, 3, 3, 81), (2, 6, 2, 79), (2, 8, 4, 76), (2, 12, 2, 79), (2, 14, 2, 81),
    (3, 0, 6, 84), (3, 6, 2, 83), (3, 8, 4, 81), (3, 12, 2, 79), (3, 14, 2, 76),
    (4, 0, 2, 76), (4, 2, 2, 79), (4, 4, 2, 81), (4, 6, 4, 84), (4, 10, 2, 81), (4, 12, 2, 79), (4, 14, 2, 81),
    (5, 0, 4, 83), (5, 4, 2, 79), (5, 6, 4, 86), (5, 10, 2, 83), (5, 12, 2, 81), (5, 14, 2, 79),
]
HOOK_MEL = HOOK_HEAD + [
    (6, 0, 3, 84), (6, 3, 3, 86), (6, 6, 6, 88), (6, 12, 2, 86), (6, 14, 2, 84),
    (7, 0, 8, 84), (7, 8, 2, 79), (7, 10, 2, 81), (7, 12, 2, 84), (7, 14, 2, 86),
]
# 曲の最後のフックは、主音まで駆け上がって伸ばす
HOOK_END = HOOK_HEAD + [
    (6, 0, 3, 84), (6, 3, 3, 86), (6, 6, 2, 88), (6, 8, 3, 91), (6, 11, 3, 93), (6, 14, 2, 95),
    (7, 0, 12, 96),
]
# イントロで先に聴かせる、フックの骨組みだけ（4 小節）
HOOK_HINT = [
    (0, 0, 4, 76), (0, 4, 2, 81), (0, 6, 6, 84), (0, 12, 4, 81),
    (1, 0, 6, 79), (1, 6, 2, 74), (1, 8, 2, 76), (1, 10, 6, 79),
    (2, 0, 6, 83), (2, 6, 2, 79), (2, 8, 6, 76), (2, 14, 2, 81),
    (3, 0, 12, 84),
]

# A メロ（8 小節）。裏拍から入る
VERSE_HEAD = [
    (0, 2, 2, 76), (0, 4, 2, 79), (0, 6, 2, 81), (0, 8, 4, 79), (0, 12, 2, 76), (0, 14, 2, 74),
    (1, 2, 2, 74), (1, 4, 2, 79), (1, 6, 2, 81), (1, 8, 4, 79), (1, 12, 2, 74), (1, 14, 2, 71),
    (2, 2, 2, 72), (2, 4, 2, 76), (2, 6, 2, 79), (2, 8, 6, 81), (2, 14, 2, 79),
    (3, 0, 6, 79), (3, 6, 2, 76), (3, 8, 4, 74), (3, 12, 4, 71),
    (4, 2, 2, 69), (4, 4, 2, 72), (4, 6, 2, 77), (4, 8, 4, 76), (4, 12, 2, 77), (4, 14, 2, 81),
    (5, 0, 4, 79), (5, 4, 2, 76), (5, 6, 2, 72), (5, 8, 4, 76), (5, 12, 4, 79),
]
VERSE_A = VERSE_HEAD + [
    (6, 2, 2, 77), (6, 4, 2, 81), (6, 6, 2, 84), (6, 8, 4, 81), (6, 12, 2, 77), (6, 14, 2, 74),
    (7, 0, 4, 74), (7, 4, 4, 79), (7, 8, 6, 83),
]
# 次のセクションへ向かって上がって終わる形
VERSE_B = VERSE_HEAD + [
    (6, 2, 2, 77), (6, 4, 2, 81), (6, 6, 2, 84), (6, 8, 4, 86), (6, 12, 2, 84), (6, 14, 2, 81),
    (7, 0, 6, 83), (7, 6, 2, 79), (7, 8, 8, 86),
]

# ブレイク 1（8 小節）。ゆったりした B メロの前半
PRE_A = [
    (0, 0, 6, 81), (0, 6, 2, 79), (0, 8, 4, 76), (0, 12, 2, 76), (0, 14, 2, 79),
    (1, 0, 6, 79), (1, 6, 2, 76), (1, 8, 6, 74), (1, 14, 2, 76),
    (2, 0, 2, 77), (2, 2, 2, 79), (2, 4, 4, 81), (2, 8, 4, 84), (2, 12, 4, 81),
    (3, 0, 8, 79), (3, 8, 4, 76), (3, 12, 4, 79),
    (4, 0, 6, 81), (4, 6, 2, 79), (4, 8, 4, 76), (4, 12, 2, 76), (4, 14, 2, 79),
    (5, 0, 6, 79), (5, 6, 2, 76), (5, 8, 4, 74), (5, 12, 2, 76), (5, 14, 2, 79),
    (6, 0, 2, 81), (6, 2, 2, 84), (6, 4, 4, 86), (6, 8, 4, 84), (6, 12, 4, 81),
    (7, 0, 8, 83), (7, 8, 8, 86),
]

# ビルド（8 小節）。1 小節ごとに 1 音ずつ上がっていく B メロの後半を 2 回
_RISE = [
    (0, 0, 3, 81), (0, 3, 3, 81), (0, 6, 2, 79), (0, 8, 3, 77), (0, 11, 3, 81), (0, 14, 2, 86),
    (1, 0, 3, 83), (1, 3, 3, 83), (1, 6, 2, 81), (1, 8, 3, 79), (1, 11, 3, 83), (1, 14, 2, 88),
]
_RISE2 = [(b + 4, pos, length, m) for b, pos, length, m in _RISE]
BUILD_MEL = (
    _RISE
    + [(2, 0, 3, 84), (2, 3, 3, 84), (2, 6, 2, 81), (2, 8, 4, 84), (2, 12, 4, 86),
       (3, 0, 8, 86), (3, 8, 4, 83), (3, 12, 4, 86)]
    + _RISE2
    + [(6, 0, 3, 84), (6, 3, 3, 84), (6, 6, 2, 81), (6, 8, 4, 84), (6, 12, 4, 86),
       (7, 0, 12, 86)]
)
# 2 回目は最後の 2 小節を G → A の和音に合わせて 1 音上げる（転調の入口）
BUILD_MEL_UP = BUILD_MEL[:-6] + [
    (6, 0, 3, 86), (6, 3, 3, 86), (6, 6, 2, 83), (6, 8, 4, 86), (6, 12, 4, 88),
    (7, 0, 12, 88),
]

# サビ（16 小節）
_CHO_A = [(0, 0, 2, 84), (0, 2, 2, 84), (0, 4, 3, 81), (0, 7, 3, 84), (0, 10, 2, 86), (0, 12, 4, 88)]
_CHO_B = [(1, 0, 2, 86), (1, 2, 2, 86), (1, 4, 3, 83), (1, 7, 3, 86), (1, 10, 2, 88), (1, 12, 4, 86)]
CHO_HEAD = (
    _CHO_A
    + _CHO_B
    + [(2, 0, 4, 91), (2, 4, 2, 88), (2, 6, 2, 86), (2, 8, 4, 83), (2, 12, 2, 86), (2, 14, 2, 88),
       (3, 0, 6, 84), (3, 6, 2, 81), (3, 8, 2, 79), (3, 10, 2, 81), (3, 12, 4, 84)]
    + [(b + 4, pos, length, m) for b, pos, length, m in _CHO_A]
    + [(5, 0, 2, 86), (5, 2, 2, 86), (5, 4, 3, 83), (5, 7, 3, 86), (5, 10, 2, 88), (5, 12, 4, 91),
       (6, 0, 6, 88), (6, 6, 2, 86), (6, 8, 4, 84), (6, 12, 2, 79), (6, 14, 2, 84)]
)
CHO_MEL = (
    CHO_HEAD
    + [(7, 0, 4, 84), (7, 4, 2, 86), (7, 6, 2, 88), (7, 8, 4, 91), (7, 12, 2, 88), (7, 14, 2, 86)]
    + [(b + 8, pos, length, m) for b, pos, length, m in _CHO_A + _CHO_B]
    + [(10, 0, 4, 88), (10, 4, 2, 86), (10, 6, 2, 83), (10, 8, 4, 80), (10, 12, 2, 83), (10, 14, 2, 86),
       (11, 0, 6, 84), (11, 6, 2, 83), (11, 8, 4, 81), (11, 12, 2, 84), (11, 14, 2, 88),
       (12, 0, 3, 89), (12, 3, 3, 88), (12, 6, 2, 86), (12, 8, 3, 89), (12, 11, 3, 88), (12, 14, 2, 86),
       (13, 0, 3, 91), (13, 3, 3, 89), (13, 6, 2, 86), (13, 8, 4, 83), (13, 12, 2, 86), (13, 14, 2, 88),
       (14, 0, 2, 88), (14, 2, 2, 86), (14, 4, 8, 84),
       (15, 0, 2, 79), (15, 2, 2, 84), (15, 4, 2, 88), (15, 6, 2, 91), (15, 8, 6, 96)]
)
# ブレイク 2 で静かに鳴らす、サビの前半（8 小節）
CHO_SOFT = CHO_HEAD + [(7, 0, 4, 84), (7, 4, 2, 86), (7, 6, 2, 88), (7, 8, 8, 91)]

# グルーヴ（8 小節）。矩形波のソロ
SOLO = (
    run(0, [81, 84, 89, 84, 81, 84, 89, 93, 89, 84, 81, 84, 89, 84, 81, 77])
    + run(1, [79, 83, 86, 83, 79, 83, 86, 91, 86, 83, 79, 83, 86, 83, 79, 74])
    + [(2, 0, 2, 76), (2, 2, 2, 79), (2, 4, 2, 83), (2, 6, 4, 88), (2, 10, 2, 86), (2, 12, 2, 83), (2, 14, 2, 79),
       (3, 0, 6, 81), (3, 6, 2, 84), (3, 8, 2, 88), (3, 10, 2, 84), (3, 12, 4, 81)]
    + run(4, [77, 81, 84, 81, 77, 81, 84, 89, 84, 81, 77, 81, 84, 89, 93, 89])
    + run(5, [79, 83, 86, 83, 79, 83, 86, 91, 86, 91, 95, 91, 86, 83, 79, 83])
    + [(6, 0, 2, 84), (6, 2, 2, 88), (6, 4, 2, 91), (6, 6, 4, 96), (6, 10, 2, 91), (6, 12, 2, 88), (6, 14, 2, 84)]
    + run(7, [79, 84, 88, 91, 84, 88, 91, 96])
    + [(7, 8, 6, 96)]
)

# サビのストリングス（16 小節）。メロディの下で和音の音をゆっくりつなぐ
STR_HEAD = [
    (0, 0, 16, 69), (1, 0, 16, 71), (2, 0, 8, 71), (2, 8, 8, 74), (3, 0, 16, 72),
    (4, 0, 16, 72), (5, 0, 16, 74), (6, 0, 16, 76),
]
STR_CHO = STR_HEAD + [
    (7, 0, 8, 79), (7, 8, 8, 82),
    (8, 0, 16, 81), (9, 0, 16, 83), (10, 0, 8, 80), (10, 8, 8, 83), (11, 0, 8, 76), (11, 8, 8, 81),
    (12, 0, 8, 77), (12, 8, 8, 81), (13, 0, 8, 79), (13, 8, 8, 83), (14, 0, 16, 79),
    (15, 0, 8, 79), (15, 8, 8, 84),
]
STR_HOOK = STR_HEAD + [(7, 0, 16, 79)]  # フックと同じ和音進行の 8 小節用

Voice = Callable[[int, int], np.ndarray]  # (MIDI ノート, ノートオフまでのサンプル数) → 波形


def lay(out: np.ndarray, notes: list[tuple[int, int, int, int]], voice: Voice, start_bar: int,
        shift: int = 0, gain: float = 1.0, gate: float = 0.9) -> None:
    """メロディを start_bar から out に置く。その小節の移調も足す。"""
    for b, pos, length, m in notes:
        bar = start_bar + b
        add(out, voice(m + shift + key(bar), int(length * S16 * gate)), bar * BAR + pos * S16, gain)


# ================================================================ リズムの骨組み


def kick_steps(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。"""
    if bar in GAP_BARS:
        return [0, 4, 8]
    if bar in FULL or bar in BUILDS or bar in OUTRO_BEAT:
        return [0, 4, 8, 12]
    if bar in VERSES:
        return [0, 6, 10] if bar % 2 == 0 else [0, 3, 6, 10]
    return []


# (小節, 16 分位置)。最後の和音の頭でも 1 発鳴らす
KICKS = [(b, s) for b in range(BARS) for s in kick_steps(b)] + [(BARS, 0)]
KICK_BEATS = [b * 4 + s / 4 for b, s in KICKS]


def sidechain(depth: float, release: float = 0.5) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


def gap() -> np.ndarray:
    """サビ直前の 1 拍だけ 0 になるゲイン。残響をかける前の音に掛けて、余韻だけを残す。"""
    g = np.ones(N)
    ramp = int(0.005 * SR)
    for b in GAP_BARS:
        start = b * BAR + 3 * BEAT
        g[start - ramp : start] = np.linspace(1.0, 0.0, ramp)
        g[start : (b + 1) * BAR] = 0.0
    return g[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが急降下するサイン波の胴鳴りに、909 のクリックを重ねた短いキック。"""
    n = int(0.24 * SR)
    t = np.arange(n) / SR
    freq = 61.0 + 110.0 * np.exp(-t / 0.035) + 480.0 * np.exp(-t / 0.006)
    body = saturate(sine(freq, n) * np.exp(-t / 0.10), 1.6)
    body = bell(body, 280.0, -4.0, 0.9)  # 箱鳴りする帯域を抑える
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 900.0)
    hit = body.copy()
    add(hit, click, 0, 0.7)
    hit = bell(hit, 50.0, 4.0, 1.2)  # 基準に合わせて sub を足す
    hit = fade(hp(hit, 28.0), 0.0003, 0.04)
    out = np.zeros(N)
    for b, s in KICKS:
        # サビを際立たせるため、それ以外の場面では少し抑える
        level = db(-1.5) if b in VERSES else db(-1.0) if b in BUILDS else db(-3.0) if b in OUTRO_BEAT else 1.0
        add(out, hit, b * BAR + s * S16, level)
    return stereo(out)


def snare() -> np.ndarray:
    """2・4 拍のスネア。サビは 909 のスネアにクラップを重ね、A メロは軽くして指を鳴らす音を足す。"""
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
        if b in ROLLS:
            continue  # ロールは Fills が鳴らす
        if b in FULL:
            hit, level = full, 1.0
        elif b in VERSES:
            hit, level = light, 1.0
        elif b in BUILDS:
            hit, level = clap, 0.8
        elif b in OUTRO_BEAT:
            hit, level = light, 0.8
        else:
            continue
        for q in (1, 3):
            add(out, hit, b * BAR + q * BEAT, level)
    wet = reverb(out, rt60=0.8, predelay=0.01, bright=0.6, lowcut=500.0, seed=11)
    return shelf(hp(out + wet * db(-12), 160.0), 5000.0, 3.0)  # 基準に合わせて high を足す


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.06 * SR)], 0, 0.03)
    opened = fade(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.15 * SR)], 0, 0.06)
    closed, opened = pan(mono(closed), 0.18), pan(mono(opened), -0.12)
    four = np.zeros((2 * BAR, 2))  # 4 つ打ちの場面: 裏拍にオープン、その間を 16 分のクローズで埋める
    two = np.zeros((2 * BAR, 2))  # A メロとビルド: 8 分のクローズ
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
    out = place(split(four), sorted(FULL))
    out += place(split(two), sorted(VERSES | BUILDS | OUTRO_BEAT)) * 0.85
    out = shelf(hp(out * gap(), 500.0), 9000.0, 3.0)
    return shelf(out, 10000.0, 4.0)  # 基準に合わせて air を足す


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
    out = place(split(shake), sorted(FULL)) * 0.5

    # 2 小節でひと回りするウッドブロック: (16 分位置, 音, 強さ)
    blocks = [
        [(3, high, 0.6), (6, low, 0.5), (11, high, 0.5), (14, low, 0.6)],
        [(3, high, 0.6), (6, high, 0.45), (9, low, 0.5), (14, high, 0.5), (15, low, 0.6)],
    ]
    for b in range(BARS):
        quiet = b < HOOK or b in BREAKS or b >= OUTRO  # ビートが無い場面
        if quiet:
            for pos in (4, 12):
                add(out, clave, b * BAR + pos * S16, 0.4)
        if b in VERSES or (quiet and b % 8 >= 4):
            for pos, hit, vel in blocks[b % 2]:
                add(out, hit, b * BAR + pos * S16, vel)
        if CHO2 <= b < OUTRO:  # 2 回目のサビからはタンバリンを足す
            for pos, vel in ((4, 0.5), (12, 0.5), (14, 0.3)):
                add(out, tamb, b * BAR + pos * S16, vel)
    out = shelf(hp(out * gap(), 400.0), 9000.0, 2.0)
    return shelf(out, 10000.0, 4.0)  # 基準に合わせて air を足す


def fills() -> np.ndarray:
    """ビルドのスネアロールと、フレーズ終わりのフィル。"""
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

    def tom_fill(bar: int) -> None:
        for pos, tom, p in [(8, tom_hi, -0.3), (10, tom_hi, -0.3), (11, tom_mid, 0.0),
                            (13, tom_mid, 0.0), (14, tom_low, 0.3), (15, tom_low, 0.3)]:
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.6)

    roll(BUILD1 + 4)
    roll(BUILD2 + 4)
    snare_fill(HOOK - 1, [8, 10, 12, 13, 14, 15])
    tom_fill(VERSE1 - 1)
    snare_fill(VERSE1 - 1, [12, 14, 15])
    snare_fill(VERSE1 + 7, [14, 15])
    tom_fill(BREAK1 - 1)
    snare_fill(CHO1 + 7, [12, 14, 15])
    tom_fill(GROOVE - 1)
    snare_fill(GROOVE - 1, [12, 13, 14, 15])
    snare_fill(VERSE2 - 1, [8, 10, 12, 13, 14, 15])
    tom_fill(BREAK2 - 1)
    snare_fill(CHO2 + 7, [12, 14, 15])
    tom_fill(OUT - 1)
    snare_fill(OUT - 1, [12, 13, 14, 15])
    snare_fill(OUT + 7, [12, 14, 15])
    tom_fill(OUTRO - 1)
    snare_fill(OUTRO - 1, [8, 10, 12, 13, 14, 15])

    wet = reverb(out, rt60=1.0, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 160.0)


# ================================================================ ベース


def sub() -> np.ndarray:
    """ルートを伸ばすサイン波。キックに合わせて沈める。"""
    x = np.zeros(N)
    for b in range(BARS):
        level = (1.0 if b in FULL else 0.85 if b in VERSES else 0.8 if b in BUILDS or b in OUTRO_BEAT
                 else 0.55 if b in BREAKS or INTRO + 4 <= b < HOOK else 0.0)  # 静かな場面は小さく支えるだけ
        if level:
            # 小節ごとに位相を 0 から始めて、同じ和音の小節が同じ波形になるようにする
            f = midi_hz(36 + (chord(b).bass + key(b)) % 12)
            x[b * BAR : (b + 1) * BAR] = fade(sine(f, BAR), 0.004, 0.004) * level
    n = 2 * BAR  # 最後の和音は伸ばして消える
    f = midi_hz(36 + (chord(BARS).bass + key(BARS)) % 12)
    x[BARS * BAR : BARS * BAR + n] = fade(sine(f, n), 0.004, 0.0) * np.exp(-np.arange(n) / SR / 0.7)
    x = saturate(x * 0.9, 1.4)
    x = hp(lp(x, 220.0), 30.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.9, release=0.5, curve=1.6)
    return stereo(x) * gap()


@lru_cache(maxsize=None)
def bass_note(m: int, gate_n: int, vel: float, pop: bool) -> np.ndarray:
    """フィルターがすばやく閉じる、はじくようなシンセベース。pop は高い音で、明るく短くする。"""
    n = gate_n + int(0.04 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = saw(f, n) * 0.7 + square(f, n, 0.1) * 0.4 + saw(f * 2.0, n, 0.3) * 0.2
    peak, decay = (3200.0, 0.05) if pop else (1700.0, 0.08)
    x = svf(x, 200.0 + peak * vel * np.exp(-t / decay), q=1.4, poles=4)
    return x * adsr(n, gate_n, 0.002, 0.11, 0.5, 0.025) * vel


def bass_bar(bar: int) -> list[tuple[int, int, int, float, bool]]:
    """その小節のベース: (16 分位置, 16 分での長さ, MIDI ノート, 強さ, 高くはじく音か)。"""
    c, k = chord(bar), key(bar)
    r, a, o = c.bass + k, c.alt + k, c.bass + k + 12
    if bar in FULL:  # 8 分で刻み、和音の合間でオクターブ上をはじく
        end = a if bar % 4 == 3 else r  # フレーズの終わりは和音の別の音へ動く
        return [(0, 2, r, 1.0, False), (2, 2, r, 0.8, False), (4, 2, o, 0.9, True), (6, 2, r, 0.85, False),
                (8, 2, r, 1.0, False), (10, 2, o, 0.9, True), (12, 2, end, 0.9, False), (14, 2, o, 0.9, True)]
    if bar in VERSES:  # キックに合わせて跳ねる
        if bar % 2 == 0:
            return [(0, 3, r, 1.0, False), (3, 1, r, 0.6, False), (6, 2, r, 0.9, False), (8, 2, o, 0.85, True),
                    (10, 2, r, 0.9, False), (12, 2, a, 0.8, False), (14, 2, o, 0.85, True)]
        return [(0, 2, r, 1.0, False), (3, 1, r, 0.6, False), (4, 2, o, 0.85, True), (6, 2, r, 0.9, False),
                (10, 2, r, 0.9, False), (12, 1, a, 0.7, False), (13, 1, a, 0.7, False), (14, 2, o, 0.85, True)]
    if bar in BUILDS:  # ルートを 8 分で刻みながら強くしていく
        vel = 0.6 + 0.4 * (bar - (BUILD1 if bar < CHO1 else BUILD2)) / 7.0
        return [(pos, 2, r, round(vel * (1.0 if pos % 4 == 0 else 0.85), 3), False) for pos in range(0, 16, 2)]
    if bar in OUTRO_BEAT:
        return [(0, 14, r, 0.9, False)]
    return []


def bass() -> np.ndarray:
    out = np.zeros(N)
    for bar in range(BARS):
        for pos, length, m, vel, pop in bass_bar(bar):
            add(out, bass_note(m, int(length * S16 * 0.85), vel, pop), bar * BAR + pos * S16)
    add(out, bass_note(chord(BARS).bass + key(BARS), 8 * S16, 1.0, False), BARS * BAR)
    out = saturate(hp(out, 70.0), 1.5)
    out *= pump(N, BEAT, KICK_BEATS, 0.55, 0.4)
    return stereo(out) * gap()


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


def chords() -> np.ndarray:
    """スーパーソウの和音。サビでは 3・3・2 の刻みで鳴らし、ビルドでは伸ばしてフィルターを開く。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        c = chord(bar)
        notes = tuple(m + key(bar) for m in c.pad + c.top)
        if bar in FULL:
            for pos, length in ((0, 6), (6, 6), (12, 4)):
                add(out, stab(notes, int(length * S16 * 0.85)), bar * BAR + pos * S16)
        elif bar in BUILDS:
            add(out, stab(notes, BAR - int(0.02 * SR)), bar * BAR)
    c = chord(BARS)
    add(out, stab(tuple(m + key(BARS) for m in c.pad + c.top), 2 * BAR), BARS * BAR)
    cutoff = automate([(0, 9000), (VERSE1, 9000), (BUILD1, 500), (CHO1 - 0.25, 7000), (CHO1, 13000),
                       (GROOVE, 13000), (GROOVE + 0.01, 7000), (VERSE2, 7000), (BUILD2, 500),
                       (CHO2 - 0.25, 7500), (CHO2, 14000), (BARS, 14000), (BARS + TAIL, 5000)], log=True)
    level = automate([(0, 0.85), (VERSE1, 0.85), (BUILD1, 0.35), (CHO1 - 0.25, 0.9), (CHO1, 1.0),
                      (GROOVE, 1.0), (GROOVE + 0.01, 0.8), (VERSE2, 0.8), (BUILD2, 0.35),
                      (CHO2 - 0.25, 0.9), (CHO2, 1.0), (BARS + TAIL, 1.0)])
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    out = hp(out, 200.0) * gap()
    out = out * sidechain(0.75, 0.5)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return shelf(out + wet * db(-13), 4000.0, 4.0)  # 基準に合わせて high を足す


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


# 伴奏の刻み: (16 分位置, 16 分での長さ, 強さ)
COMP = [(0, 3, 1.0), (3, 3, 0.55), (6, 4, 0.85), (10, 2, 0.6), (12, 2, 0.8), (14, 2, 0.5)]


def piano() -> np.ndarray:
    out = np.zeros((N, 2))

    def hit(bar: int, pos: int, ring: int, vel: float, notes: list[int]) -> None:
        """和音を 1 回弾く。低い音からわずかにずらして鳴らす。"""
        start = bar * BAR + pos * S16
        for i, m in enumerate(sorted(set(notes))):
            add(out, piano_note(m + key(bar), round(vel, 2), ring * S16), start + i * int(0.004 * SR))

    for bar in range(BARS):
        c = chord(bar)
        left = [48 + c.bass % 12]
        if bar in FULL or bar in VERSES:
            level = 1.0 if bar in VERSES else 0.75
            for pos, ring, vel in COMP:
                notes = left + c.pad if pos == 0 else c.pad if vel >= 0.8 else c.pad[1:]
                hit(bar, pos, ring, vel * level, notes)
        elif BREAK1 <= bar < BUILD1:  # 8 分の分散和音
            for i, m in enumerate(left + c.pad + [c.pad[2], c.pad[1], c.pad[2]]):
                hit(bar, i * 2, 6, 0.95 if i == 0 else 0.72, [m])
        elif BREAK2 <= bar < BUILD2:  # サビと同じ 3・3・2 の刻みを静かに
            for pos, ring, vel in ((0, 6, 0.95), (6, 6, 0.78), (12, 4, 0.84)):
                hit(bar, pos, ring, vel, (left if pos == 0 else []) + c.pad)
        elif bar in BUILDS:  # 8 分で和音を刻みながら強くしていく
            prog = (bar - (BUILD1 if bar < CHO1 else BUILD2)) / 8.0
            for pos in range(0, 16, 2):
                vel = (0.45 + 0.5 * prog) * (1.0 if pos % 4 == 0 else 0.8)
                hit(bar, pos, 2, vel, (left if pos % 8 == 0 else []) + c.pad)
        elif INTRO + 4 <= bar < HOOK or bar >= OUTRO:  # 小節の頭で伸ばす
            hit(bar, 0, 16, 0.6, left + c.pad)
    c = chord(BARS)
    hit(BARS, 0, 48, 0.9, [36 + c.bass % 12, 48 + c.bass % 12] + c.pad + c.top)

    out = hp(out, 90.0) * gap()
    out = out * sidechain(0.2, 0.4)
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.45, lowcut=300.0, seed=24)
    out = shelf(out + wet * db(-14), 5000.0, 2.0)
    return shelf(out, 3000.0, 4.0)  # 基準に合わせて mid から上を足す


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
        level = (0.9 if bar < HOOK else 0.45 if bar in VERSES else 1.0 if bar in BREAKS
                 else 0.8 if bar in BUILDS else 0.9 if bar >= OUTRO else 0.0)
        if level:
            add(out, pad_chord(tuple(m + key(bar) for m in chord(bar).pad), n, BAR), bar * BAR, level)
    last = tuple(m + key(BARS) for m in chord(BARS).pad)
    add(out, pad_chord(last, 3 * BAR, int(1.5 * BAR)), BARS * BAR, 0.9)
    lfo = 1.0 + 0.2 * np.sin(2 * np.pi * np.arange(N) / (8 * BAR))
    out = svf(out, 2200.0 * lfo, q=0.8, poles=4)
    out = hp(out, 180.0) * gap()
    low = lp(out, 300.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    wet = reverb(out, rt60=3.0, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


# ================================================================ コロコロした音


@lru_cache(maxsize=None)
def pluck_note(m: int, vel: float) -> np.ndarray:
    """矩形波の短いプラック。"""
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = square(f, n, 0.0, 0.5) * 0.7 + square(f * 2.0, n, 0.0, 0.25) * 0.3
    x = svf(x, 900.0 + 7000.0 * vel * np.exp(-t / 0.05), q=1.2)
    return x * np.minimum(1.0, t / 0.001) * np.exp(-t / 0.07) * vel


ARP16 = [0, 2, 1, 2, 3, 2, 1, 2, 0, 2, 1, 2, 3, 2, 1, 3]
ACCENTS = {0, 3, 6, 8, 11, 14}
TRESILLO = [(0, 0), (3, 1), (6, 2), (8, 3), (11, 2), (14, 1)]  # (16 分位置, arp の何番目か)


def pluck() -> np.ndarray:
    """16 分のアルペジオ。1 音ごとに左右へ振り分ける。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        c, k = chord(bar), key(bar) + 12
        busy = (bar in FULL and not GROOVE <= bar < VERSE2) or INTRO + 4 <= bar < HOOK or bar >= OUTRO
        sparse = VERSE1 + 8 <= bar < BREAK1 or VERSE2 <= bar < BREAK2
        if busy:
            for pos in range(16):
                note = pluck_note(c.arp[ARP16[pos]] + k, 1.0 if pos in ACCENTS else 0.5)
                add(out, pan(note, 0.55 if pos % 2 else -0.55), bar * BAR + pos * S16)
        elif sparse:  # A メロの後半は間を空けて鳴らす
            for j, (pos, i) in enumerate(TRESILLO):
                add(out, pan(pluck_note(c.arp[i] + k, 0.9), 0.55 if j % 2 else -0.55), bar * BAR + pos * S16)
    cutoff = automate([(0, 700), (INTRO + 4, 700), (HOOK, 5000), (HOOK + 0.01, 9000), (OUTRO, 9000),
                       (BARS, 1500), (BARS + TAIL, 1500)], log=True)
    level = automate([(0, 0.5), (INTRO + 4, 0.5), (HOOK, 0.8), (HOOK + 0.01, 1.0), (VERSE1, 1.0),
                      (VERSE1 + 0.01, 0.6), (CHO1, 0.6), (CHO1 + 0.01, 0.8), (VERSE2, 0.8),
                      (VERSE2 + 0.01, 0.6), (BREAK2, 0.6), (BREAK2 + 0.01, 0.8), (CHO2, 0.8), (CHO2 + 0.01, 0.9),
                      (OUT, 0.9), (OUT + 0.01, 1.0), (OUTRO, 1.0), (OUTRO + 0.01, 0.7), (BARS, 0.3),
                      (BARS + TAIL, 0.3)])
    out = svf(out, cutoff, q=0.9) * level[:, None]
    out = hp(out, 300.0) * gap()
    out = out * sidechain(0.35, 0.45)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.35, 4500.0) * db(-11)
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.45, lowcut=400.0, seed=23)
    return shelf(out + wet * db(-13), 4000.0, 4.0)  # 基準に合わせて high を足す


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


ROLL16 = [0, 2, 1, 2, 0, 2, 1, 3, 0, 2, 1, 2, 3, 2, 1, 2]  # 16 分で転がる分散和音
FIGURE8 = [0, 1, 2, 3, 2, 1, 2, 1]  # 8 分の分散和音
OFFBEATS = [(2, 3), (6, 2), (10, 3), (14, 1)]  # 裏拍の合いの手: (16 分位置, arp の何番目か)


def marimba() -> np.ndarray:
    out = np.zeros((N, 2))

    def put(bar: int, pos: int, i: int, vel: float) -> None:
        note = marimba_note(chord(bar).arp[i] + key(bar), vel)
        add(out, pan(note, 0.3 if (pos // 2) % 2 else -0.3), bar * BAR + pos * S16)

    for bar in range(BARS):
        rolling = VERSE1 + 8 <= bar < BREAK1 or GROOVE <= bar < BREAK2
        figure = INTRO + 4 <= bar < HOOK or BREAK1 + 4 <= bar < BUILD1 or bar in range(BREAK2, BUILD2) or bar >= OUTRO
        if rolling:
            for pos in range(16):
                put(bar, pos, ROLL16[pos], 1.0 if pos % 4 == 0 else 0.75 if pos % 2 == 0 else 0.6)
        elif figure:
            for j, i in enumerate(FIGURE8):
                put(bar, j * 2, i, 0.8 if j % 2 == 0 else 0.65)
        elif CHO2 <= bar < OUTRO:
            for pos, i in OFFBEATS:
                put(bar, pos, i, 0.9)
    out = hp(out, 220.0) * gap()
    out = out * sidechain(0.25, 0.4)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.5, lowcut=400.0, seed=31)
    return shelf(out + wet * db(-15), 2500.0, 4.0)  # 基準に合わせて mid から上を足す


@lru_cache(maxsize=None)
def musicbox_note(m: int, gate_n: int) -> np.ndarray:
    """Core Library のオルゴール（実音は MIDI 84）のピッチを変えて鳴らす。"""
    src = load("One Shots/Instrument/Mallets/Music Box C4.aif")
    shift = m - 84
    n = gate_n + int(0.5 * SR)  # 弾いたあとも響かせる
    x = repitch(src[: int(n * 2.0 ** (shift / 12.0)) + 4], shift)[:n]
    return fade(x, 0.0, 0.15)


def musicbox() -> np.ndarray:
    out = np.zeros((N, 2))

    def motif(bar: int, gain: float) -> None:
        """8 分の分散和音。2 小節に 1 回、最後の拍を 16 分で転がす。"""
        c, k = chord(bar), key(bar) + 12
        if bar % 2 == 0:
            steps = list(zip(range(0, 16, 2), (0, 1, 2, 3, 2, 1, 2, 3)))
        else:
            steps = list(zip(range(0, 12, 2), (0, 1, 2, 3, 2, 1))) + [(12, 3), (13, 2), (14, 1), (15, 2)]
        for pos, i in steps:
            add(out, musicbox_note(c.arp[i] + k, 2 * S16), bar * BAR + pos * S16,
                gain * (1.0 if pos % 4 == 0 else 0.75))

    for bar in range(INTRO, HOOK):
        motif(bar, 1.0)
    for bar in range(OUTRO, BARS):
        motif(bar, 0.9)
    lay(out, PRE_A, musicbox_note, BREAK1)
    lay(out, CHO_SOFT, musicbox_note, BREAK2)
    for i, m in enumerate(chord(BARS).arp):  # 最後の和音を下から転がす
        add(out, musicbox_note(m + key(BARS) + 12, 8 * S16), BARS * BAR + i * S16, 0.6)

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


def bells() -> np.ndarray:
    out = np.zeros((N, 2))

    def cascade(bar: int) -> None:
        """メロディの合間に和音の音を 3 つ鳴らす。偶数小節は下り、奇数小節は上り。"""
        c, k = chord(bar), key(bar) + 12
        steps = [(0, 3), (3, 2), (6, 1)] if bar % 2 == 0 else [(8, 1), (11, 2), (14, 3)]
        for pos, i in steps:
            add(out, bell_note(c.arp[i] + k, 3 * S16), bar * BAR + pos * S16, 0.6)

    for bar in bars((VERSE1 + 8, BREAK1), (VERSE2, BREAK2)):
        cascade(bar)
    lay(out, HOOK_HINT, bell_note, INTRO + 4, gain=0.7)
    lay(out, [n for n in PRE_A if n[0] >= 4], bell_note, BREAK1, shift=12, gain=0.6)
    lay(out, CHO_MEL, bell_note, CHO1)
    lay(out, [n for n in CHO_SOFT if n[0] >= 4], bell_note, BREAK2, shift=12, gain=0.5)
    lay(out, CHO_MEL, bell_note, CHO2)
    lay(out, CHO_MEL, bell_note, CHO2, shift=12, gain=0.4)
    lay(out, HOOK_END, bell_note, OUT + 8, gain=0.8)
    lay(out, HOOK_END, bell_note, OUT + 8, shift=12, gain=0.3)

    out = hp(out, 500.0)
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0) * db(-12)
    wet = reverb(out, rt60=2.2, predelay=0.03, bright=0.5, lowcut=400.0, seed=25)
    return shelf(out + wet * db(-10), 4000.0, 4.0)  # 基準に合わせて high から上を足す


# ================================================================ メロディの楽器


@lru_cache(maxsize=None)
def lead_note(m: int, gate_n: int) -> np.ndarray:
    """左右で少しピッチをずらしたパルス波のリード。

    音の頭を下からしゃくり上げ、伸ばす音には遅れてビブラートをかける。
    """
    n = gate_n + int(0.12 * SR)
    t = np.arange(n) / SR
    cents = -90.0 * np.exp(-t / 0.014) + 14.0 * np.sin(2 * np.pi * 6.0 * t) * np.clip((t - 0.18) / 0.15, 0.0, 1.0)
    f = midi_hz(m) * 2.0 ** (cents / 1200.0)

    def pulse(cents_off: float, phase: float) -> np.ndarray:
        fr = f * 2.0 ** (cents_off / 1200.0)
        return (saw(fr, n, phase) - saw(fr, n, (phase + 0.5) % 1.0)) * 0.5

    center = saw(f, n, 0.25) * 0.5 + sine(f * 2.0, n) * 0.3 * np.exp(-t / 0.09)
    x = np.stack([pulse(5.0, 0.0) + center, pulse(-5.0, 0.5) + center], axis=1)
    x = svf(x, 3200.0 + 7000.0 * np.exp(-t / 0.10), q=0.9)
    return x * adsr(n, gate_n, 0.003, 0.16, 0.72, 0.05)[:, None]


def lead() -> np.ndarray:
    out = np.zeros((N, 2))
    lay(out, HOOK_MEL, lead_note, HOOK, gain=0.9)
    lay(out, BUILD_MEL, lead_note, BUILD1, gain=0.8)
    lay(out, CHO_MEL, lead_note, CHO1)
    lay(out, BUILD_MEL_UP, lead_note, BUILD2, gain=0.8)
    lay(out, CHO_MEL, lead_note, CHO2)
    lay(out, HOOK_MEL, lead_note, OUT)
    lay(out, HOOK_END, lead_note, OUT + 8)
    # ビルドではこもった音から開いていく
    cutoff = automate([(0, 16000), (BUILD1 - 0.01, 16000), (BUILD1, 2500), (CHO1 - 0.25, 9000), (CHO1, 16000),
                       (BUILD2 - 0.01, 16000), (BUILD2, 2500), (CHO2 - 0.25, 9000), (CHO2, 16000),
                       (BARS + TAIL, 16000)], log=True)
    out = svf(out, cutoff, q=0.8)
    out = hp(out, 300.0)
    out = out * sidechain(0.3, 0.45)
    out = soft_clip(out, 0.7 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0) * db(-13)
    wet = reverb(out, rt60=1.8, predelay=0.03, bright=0.5, lowcut=400.0, seed=22)
    out = shelf(out + wet * db(-12), 9000.0, 1.5)
    return shelf(out, 4500.0, 4.0)  # 基準に合わせて high を足す


@lru_cache(maxsize=None)
def chip_note(m: int, gate_n: int) -> np.ndarray:
    """デューティ比 25 % の矩形波。ゲーム機のような細いリード。"""
    n = gate_n + int(0.05 * SR)
    x = svf(square(midi_hz(m), n, 0.0, 0.25), 9000.0, q=0.7)
    return x * adsr(n, gate_n, 0.002, 0.08, 0.6, 0.03)


def chip() -> np.ndarray:
    """A メロのメロディとグルーヴのソロ。2 回目のサビからはリードを 1 オクターブ下で支える。"""
    out = np.zeros((N, 2))
    lay(out, VERSE_A, chip_note, VERSE1)
    lay(out, VERSE_B, chip_note, VERSE1 + 8)
    lay(out, SOLO, chip_note, GROOVE, gain=0.8)  # 16 分で埋まるぶん、ほかの場面より抑える
    lay(out, VERSE_B, chip_note, VERSE2)
    lay(out, CHO_MEL, chip_note, CHO2, shift=-12, gain=0.45)
    lay(out, HOOK_END, chip_note, OUT + 8, shift=-12, gain=0.45)
    out = hp(out, 350.0)
    out = out * sidechain(0.25, 0.4)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 2 * S16 / SR, 0.3, 5000.0) * db(-12)
    wet = reverb(out, rt60=1.2, predelay=0.02, bright=0.5, lowcut=400.0, seed=33)
    return shelf(out + wet * db(-15), 4500.0, 4.0)  # 基準に合わせて high を足す


@lru_cache(maxsize=None)
def string_note(m: int, gate_n: int) -> np.ndarray:
    n = gate_n + int(0.3 * SR)
    x = supersaw(midi_hz(m), n, np.random.default_rng(900 + m), 14.0, 0.9)
    return svf(x, 4500.0, q=0.7) * adsr(n, gate_n, 0.07, 0.4, 0.85, 0.2)[:, None]


def strings() -> np.ndarray:
    """サビでメロディの下を支えるシンセストリングス。"""
    out = np.zeros((N, 2))
    lay(out, STR_CHO, string_note, CHO1, gate=1.0)
    lay(out, STR_HOOK, string_note, BREAK2, gain=0.6, gate=1.0)
    lay(out, STR_CHO, string_note, CHO2, gate=1.0)
    lay(out, STR_CHO, string_note, CHO2, shift=12, gain=0.4, gate=1.0)
    lay(out, STR_HOOK, string_note, OUT, gain=0.85, gate=1.0)
    lay(out, STR_HOOK, string_note, OUT + 8, gain=0.85, gate=1.0)
    out = hp(out, 400.0)
    out = out * sidechain(0.4, 0.5)
    wet = reverb(out, rt60=2.4, predelay=0.03, bright=0.45, lowcut=400.0, seed=27)
    return shelf(out * db(-3) + wet * db(-9), 8000.0, -2.0)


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

    up(HOOK, 2, 0.5, 30, False)
    up(VERSE1, 1, 0.35, 32, False)
    up(BREAK1, 1, 0.4, 34, False)
    up(CHO1 - 0.25, 3.75, 1.0, 36, True)
    up(GROOVE, 1, 0.35, 38, False)
    up(VERSE2, 1, 0.35, 40, False)
    up(BREAK2, 1, 0.4, 42, False)
    up(CHO2 - 0.25, 3.75, 1.1, 44, True)
    up(OUT, 2, 0.5, 46, False)
    up(OUTRO, 1, 0.4, 48, False)
    for b, lv, seed in ((BREAK1, 0.6, 50), (CHO1, 0.8, 52), (BREAK2, 0.6, 54), (CHO2, 0.8, 56), (OUTRO, 0.6, 58)):
        down(b, 3, lv, seed)
    out = hp(out, 220.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return out + wet * db(-9)


def crash() -> np.ndarray:
    """セクションの頭のクラッシュとインパクト、頭に向かうリバースシンバル。"""
    cymbal = load("One Shots/Drums/Cymbal/Crash 909.aif")
    slam = load("One Shots/FX/Impact Slam.wav")[: int(2.5 * SR)]
    dry = np.zeros((N, 2))
    for b, lv in ((HOOK, 0.8), (VERSE1, 0.5), (VERSE1 + 8, 0.35), (CHO1, 1.0), (CHO1 + 8, 0.5), (GROOVE, 0.6),
                  (VERSE2, 0.5), (CHO2, 1.0), (CHO2 + 8, 0.5), (OUT, 0.8), (OUT + 8, 0.6), (OUTRO, 0.6),
                  (BARS, 1.0)):
        add(dry, hp(cymbal, 400.0), b * BAR, lv * 0.6)
    # キックと重なる所は低域を削り、ブレイクの頭は低域ごと鳴らす
    for b, lv, cut in ((BREAK1, 0.5, 35.0), (CHO1, 0.8, 140.0), (BREAK2, 0.5, 35.0), (CHO2, 0.9, 140.0),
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
    for b in (HOOK, BREAK1, CHO1, GROOVE, BREAK2, CHO2, OUT, OUTRO, BARS):
        add(out, rev, b * BAR - n)
    return out


# ================================================================ ミックス


CHORUS = (CHO1, CHO1 + 16)
VERSE = (VERSE1, VERSE1 + 16)
ROLL = (BUILD1 + 4, CHO1)

TRACKS = [
    Part("Kick", kick, -14.5, CHORUS, 14, 4),
    Part("Snare", snare, -28.5, CHORUS, 15, 4),
    Part("Hats", hats, -24.5, CHORUS, 17, 4),
    Part("Perc", perc, -29.0, CHORUS, 16, 4),
    Part("Fills", fills, -24.0, ROLL, 28, 8),
    Part("Sub", sub, -21.0, CHORUS, 9, 4),
    Part("Bass", bass, -20.5, CHORUS, 22, 4),
    Part("Chords", chords, -14.5, CHORUS, 24, 8),
    Part("Piano", piano, -22.0, VERSE, 18, 8),
    Part("Pad", pad, -23.0, (BREAK1, BUILD1), 19, 8),
    Part("Pluck", pluck, -17.5, (HOOK, VERSE1), 21, 8),
    Part("Marimba", marimba, -22.0, (VERSE2, BREAK2), 23, 8),
    Part("MusicBox", musicbox, -17.0, (INTRO, HOOK), 25, 8),
    Part("Bell", bells, -18.0, CHORUS, 20, 8),
    Part("Lead", lead, -14.0, CHORUS, 12, 8),
    Part("Chip", chip, -15.0, VERSE, 13, 8),
    Part("Strings", strings, -23.0, CHORUS, 26, 8),
    Part("Riser", riser, -27.0, ROLL, 41, 8),
    Part("Crash", crash, -37.0, CHORUS, 27, 8),
]
