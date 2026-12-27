"""「Sunny Side Up」: 120 BPM / C メジャーの Electronica。

目覚めに聴く曲。鳥の声とパッドだけの夜明けから始まり、カリンバ、ピアノ、打楽器、キックの順に音が増え、
ドロップで全員がそろう。

各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。

- 和音は F → G → Am → C/E の繰り返しで、8 小節のうち 7 小節目だけ C。
  サブベースは F1・G1・A1・E1 を弾き、60 Hz より下に収まる（C の小節だけ C2）。
  中域のベースはその 1 オクターブ上で、裏拍の音の直後に 16 分をもう 1 つ重ねて跳ねる。
- メロディは 16 分 2 個ぶんの短い音を表拍から始め、4 小節目と 8 小節目の後半を空ける。
  裏から入るのは、最後のドロップを締めくくる 2 小節（CLIMAX）だけ。
- フレーズの終わりではリズム隊が黙る（HOLES）。
- 音色は packs/vcsl の生楽器（カリンバ、マリンバ、ビブラフォン、グロッケン、ハープ、アップライトピアノ）が中心。
  ドロップのリード、コード、アルペジオ、ベースはシンセで作る。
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
    reslice,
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

TITLE = "Sunny Side Up"
GRID = Grid(120, bars=112)
LIMITER = (4.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (48, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
DAWN, STIR, WAKE, BREAK1, BUILD1, DROP1, GROOVE = 0, 8, 16, 32, 40, 48, 64
BREAK2, BUILD2, DROP2, OUTRO = 72, 80, 88, 104

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Dawn", DAWN, 8),  # 鳥の声とパッド。カリンバがフックの頭をゆっくり鳴らす
    ("Stir", STIR, 8),  # カリンバとピアノ。後半から、角を取ったキックが 1 拍目と 3 拍目に入る
    ("Wake", WAKE, 16),  # 4 つ打ちとベース。ビブラフォンのメロディ
    ("Breath 1", BREAK1, 8),  # ブレイク。ピアノとグロッケンでフックを先に聴かせる
    ("Rise 1", BUILD1, 8),
    ("Go 1", DROP1, 16),  # ドロップ
    ("Stride", GROOVE, 8),  # メロディを休ませて、リズムとアルペジオで進む
    ("Breath 2", BREAK2, 8),
    ("Rise 2", BUILD2, 8),
    ("Go 2", DROP2, 16),
    ("Out the Door", OUTRO, 8),  # 前半でリズムが抜け、カリンバとパッドに戻って終わる
    ("End", BARS, TAIL),
]

DROPS = set(bars((DROP1, GROOVE), (DROP2, OUTRO)))
BUILD_HEAD = bars((BUILD1, BUILD1 + 4), (BUILD2, BUILD2 + 4))  # ビルドの前半。キックが残る
BEAT_BARS = bars((WAKE, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO + 4))  # ドラムがそろっている場面

# リズム隊が黙る「抜き」: {小節: 黙り始める 16 分位置}。そこから小節の終わりまで空け、フィルか余韻だけを残す。
# Go 2 の 12 小節目は 2 拍ぶん止めて、リードの駆け上がりだけにする
HOLES = {WAKE + 15: 8, BUILD1 + 7: 12, DROP1 + 7: 12, DROP1 + 15: 12, GROOVE + 7: 8, BUILD2 + 7: 12,
         DROP2 + 7: 12, DROP2 + 11: 8, DROP2 + 15: 12, OUTRO + 3: 12}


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


def steps(*spans: tuple) -> np.ndarray:
    """区間ごとのゲイン。(開始小節, 終了小節, 値) か、区間の中で直線で変わる (開始, 終了, 始めの値, 終わりの値)。

    区間の外は 0。境目は 10 ms でつなぐ。
    """
    g = np.zeros(N)
    for a, z, *values in spans:
        i, j = int(a * BAR), min(N, int(z * BAR))
        g[i:j] = np.linspace(values[0], values[-1], j - i)
    win = np.hanning(int(0.01 * SR) | 1)
    return np.convolve(g, win / win.sum(), mode="same")


# ================================================================ 素材

VCSL = "packs/vcsl/"
STRUCK = VCSL + "Idiophones/Struck Idiophones/"
KALIMBA = VCSL + "Idiophones/Plucked Idiophones/Kalimba, Kenya/Mbira6_Normal_MainSpirit_"
GLOCK = STRUCK + "Glockenspiel"
MARIMBA = STRUCK + "Marimba"
VIBES = STRUCK + "Vibraphone/Soft Mallets"
BOWED = STRUCK + "Vibraphone/Bowed"
HARP = VCSL + "Chordophones/Composite Chordophones/Concert Harp"
UPRIGHT = VCSL + "Chordophones/Zithers/Upright Piano, Knight/Sustains"
FM_PIANO = VCSL + "Electrophones/TX81Z/FM Piano"
BONGOS = VCSL + "Membranophones/Struck Membranophones/Bongos/"
IDM = "packs/musicradar-idm/musicradar-idm-samples/"
CHILL = "packs/musicradar-chillout/musicradar-chillout-samples/Drums/Hits/"
FOUND = "packs/musicradar-found-sound/musicradar-found-sound-samples/Beats/"
CONGA = "packs/musicradar-percussion/musicradar-percussion-samples/Conga/"
BIRDS = "packs/field-recordings/Dawn chorus at Glencairnie big bungalow Craigmore DM.ogg"

# カリンバは鍵ごとに調律がずれている（平均律から -8〜+44 セント）。
# 余計な共鳴の少ない鍵だけを使い、実測した高さ（MIDI ノート）から目的の音へ移す
KALIMBA_TINES = [(58.92, "B2_k8"), (61.20, "C#3_k7"), (63.09, "D#3_k6"), (68.43, "G#3_k11"),
                 (71.18, "B3_k12"), (78.36, "F#4_k14")]


@lru_cache(maxsize=None)
def tone(folder: str, midi: float, match: str, c4: int, length: int, release: float = 0.06) -> np.ndarray:
    """音名つきのサンプルから 1 音を length サンプルで切り出す。終わりは release 秒で消す。"""
    x = sampled(folder, midi, match, c4)[:length]
    return fade(x, 0.0, min(release, 0.5 * len(x) / SR))


def onset(x: np.ndarray) -> int:
    """音量が最大の半分に達するまでのサンプル数。頭に前置きのある素材の、打点の位置。"""
    level = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    k = int(0.003 * SR)
    env = np.sqrt(np.convolve(level**2, np.ones(k) / k, mode="same"))
    return int(np.argmax(env > 0.5 * env.max()))


def attack(x: np.ndarray) -> np.ndarray:
    """打点の 2 ms 前より手前を切り落とす。頭から置けば打点が拍に乗る。"""
    return fade(x[max(0, onset(x) - int(0.002 * SR)) :], 0.001, 0.0)


# 音色: (MIDI ノート, ノートオフまでのサンプル数) → 波形。打って鳴らす楽器は、弾いた長さに関係なく響かせる
Voice = Callable[[int, int], np.ndarray]


@lru_cache(maxsize=None)
def kalimba_note(m: int, gate_n: int = 0) -> np.ndarray:
    pitch, name = min(KALIMBA_TINES, key=lambda tine: abs(tine[0] - m))
    x = repitch(load(f"{KALIMBA}{name}_vl3_rr2.wav"), m - pitch)[: int(1.4 * SR)]
    return fade(soft_clip(x, 0.45), 0.0, 0.08)  # はじく瞬間の突出を丸める


def glock_note(m: int, gate_n: int = 0) -> np.ndarray:
    """グロッケン。ファイル名より 1 オクターブ高く、平均して 13 セント高く鳴るので、そのぶん下げる。"""
    return tone(GLOCK, m - 0.13, "medium", 72, int(1.6 * SR), 0.3)


def vibes_note(m: int, gate_n: int) -> np.ndarray:
    """ビブラフォン（柔らかいマレット）。ファイル名より 1 オクターブ高く鳴る。"""
    return tone(VIBES, m, "_v2_", 72, gate_n + int(0.7 * SR), 0.35)


def marimba_note(m: int, gate_n: int = 0) -> np.ndarray:
    """マリンバ。ファイル名より 1 オクターブ高く鳴る。"""
    return tone(MARIMBA, m, "med", 72, int(0.5 * SR), 0.12)


def harp_note(m: int, gate_n: int = 0) -> np.ndarray:
    """ハープ。平均して 9 セント低く鳴るので、そのぶん上げる。"""
    return tone(HARP, m + 0.09, "mf", 60, int(2.6 * SR), 0.6)


def piano_note(m: int, length: int) -> np.ndarray:
    """アップライトピアノ。ファイル名より 1 オクターブ高く鳴る。"""
    return tone(UPRIGHT, m, "vl2", 72, length, 0.18)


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


Notes = list[tuple[int, int, int, int]]  # (小節, 16 分位置, 16 分での長さ, MIDI ノート)


def seq(*rows: str) -> Notes:
    """小節ごとの文字列をメロディにする。"""
    return [(b, pos, length, note(c)) for b, text in enumerate(rows) for pos, length, c in runs(text)]


def fig(text: str) -> list[tuple[int, int]]:
    """分散和音の 1 小節: (16 分位置, 和音の何番目の音か)。"." は休み。"""
    return [(pos, int(c)) for pos, c in enumerate(cells(text)) if c != "."]


def phrase(notes: Notes, first: int, last: int) -> Notes:
    """メロディの first 小節目から last 小節目の手前までを取り出し、小節を 0 から振り直す。"""
    return [(b - first, pos, length, m) for b, pos, length, m in notes if first <= b < last]


def lay(out: np.ndarray, notes: Notes, voice: Voice, start_bar: int, shift: int = 0, gain: float = 1.0,
        gate: float = 0.9) -> None:
    """メロディを start_bar から out に置く。拍の頭の音を少し強くする。"""
    for b, pos, length, m in notes:
        accent = 1.0 if pos % 4 == 0 else 0.88
        add(out, voice(m + shift, int(length * S16 * gate)), (start_bar + b) * BAR + pos * S16, gain * accent)


# ================================================================ 和音


class Chord(NamedTuple):
    sub: int  # サブベース。中域のベースはこの 1 オクターブ上
    pad: list[int]  # 和音の中心になる 4 音
    top: list[int]  # スーパーソウで上に重ねる音
    arp: list[int]  # プラックのアルペジオ（低い順に 5 音）
    kal: list[int]  # カリンバの分散和音（低い順に 5 音）
    mar: list[int]  # マリンバの刻み（低い順に 4 音）


CHORDS = {
    "F": Chord(29, [57, 60, 65, 67], [72, 76], [65, 69, 72, 76, 79], [60, 65, 69, 72, 76], [53, 60, 65, 69]),
    "G": Chord(31, [55, 59, 62, 69], [71, 74], [67, 71, 74, 79, 83], [62, 67, 71, 74, 79], [55, 62, 67, 71]),
    "Am": Chord(33, [57, 60, 64, 67], [72, 76], [69, 72, 76, 79, 81], [60, 64, 69, 72, 76], [57, 64, 69, 72]),
    "C/E": Chord(28, [55, 60, 62, 64], [72, 79], [64, 67, 72, 74, 79], [60, 64, 67, 72, 74], [52, 60, 64, 67]),
    "C": Chord(36, [55, 60, 64, 67], [72, 76], [67, 72, 76, 79, 84], [60, 64, 67, 72, 76], [48, 55, 64, 67]),
    "Gsus": Chord(31, [55, 60, 62, 67], [72, 74], [67, 72, 74, 79, 84], [62, 67, 72, 74, 79], [55, 60, 62, 67]),
}

MAIN8 = ["F", "G", "Am", "C/E", "F", "G", "C", "C/E"]
RISE8 = ["F", "G", "Am", "C/E", "F", "G", "Gsus", "G"]

# 1 小節に 1 つの和音
PROG = (
    ["F", "F", "C/E", "C/E", "F", "F", "Gsus", "G"]  # Dawn
    + MAIN8  # Stir
    + MAIN8 * 2  # Wake
    + MAIN8  # Breath 1
    + RISE8  # Rise 1
    + MAIN8 * 2  # Go 1
    + MAIN8  # Stride
    + MAIN8  # Breath 2
    + RISE8  # Rise 2
    + MAIN8 * 2  # Go 2
    + ["F", "G", "Am", "C/E", "F", "G", "C", "C"]  # Out the Door
)
assert len(PROG) == BARS


def chord(bar: int) -> Chord:
    """その小節の和音。曲の終わりは C で締める。"""
    return CHORDS[PROG[bar]] if bar < BARS else CHORDS["C"]


# ================================================================ メロディ
# 1 小節を 16 分のマス 16 個で書く。音名はその位置で鳴り始め、"-" は伸ばし、"." は休み

# ドロップのフック（16 小節）。どの小節も 1 拍目から入り、4・8・12・16 小節目の後半を空ける
HOOK = seq(
    "e5 . g5 . | a5 - . . | c6 . a5 . | g5 - . .",
    "d5 . g5 . | b5 - . . | a5 g5 d5 g5 | a5 - . .",
    "e5 . a5 . | c6 - . . | b5 . c6 . | e6 - . .",
    "d6 . c6 . | g5 - - . | . . . . | . . c5 d5",
    "e5 . g5 . | a5 - . . | c6 . a5 . | c6 . d6 .",
    "d6 - . . | b5 . g5 . | a5 . b5 . | d6 - . .",
    "e6 . d6 . | c6 - . . | g5 . c6 . | e6 . d6 .",
    "c6 - - - | . . . . | . . . . | . . . .",
    "e5 . g5 . | a5 - . . | c6 . a5 . | g5 - . .",
    "d5 . g5 . | b5 - . . | a5 g5 d5 g5 | a5 - . .",
    "e5 . a5 . | c6 - . . | b5 . c6 . | e6 - . .",
    "d6 . c6 . | g5 - - . | . . . . | g5 a5 c6 d6",
    "e6 . c6 . | a5 - . . | c6 . e6 . | f6 . e6 .",
    "d6 . b5 . | g5 - . . | b5 . d6 . | g6 - . .",
    "e6 . g6 . | e6 . d6 . | c6 . d6 . | e6 - . .",
    "c6 - - - | . . . . | . . . . | . . . .",
)

# Go 2 の最後の 4 小節。ここだけ頭の 2 小節を 16 分の裏から入り、残りは表拍に戻して締める
CLIMAX = seq(
    ". e6 . c6 | . a5 c6 - | e6 - . f6 | - e6 . .",
    ". d6 . b5 | . g5 b5 - | d6 - . g6 | - - . .",
    "e6 . g6 . | e6 . d6 . | c6 . d6 . | e6 . g6 .",
    "c6 - - - | - - - - | . . . . | . . . .",
)
HOOK2 = phrase(HOOK, 0, 12) + [(b + 12, pos, length, m) for b, pos, length, m in CLIMAX]

PICKUP = seq(". . . . | . . . . | . . . . | . . c5 d5")  # ドロップの直前、フックに入る 2 音

# Wake のメロディ（8 小節）。フックより低い音域で、間を広く取る
VERSE_MEL = seq(
    "a4 . c5 . | e5 - . . | . . . . | g5 . e5 .",
    "d5 - . . | . . . . | b4 . d5 . | g5 - . .",
    "e5 . c5 . | a4 - . . | . . . . | c5 . e5 .",
    "g5 - - . | . . e5 . | d5 - . . | . . . .",
    "a4 . c5 . | e5 - . . | . . . . | a5 . g5 .",
    "d5 - . . | . . . . | g5 . b5 . | a5 - . .",
    "g5 . e5 . | c5 - . . | d5 . e5 . | g5 - . .",
    "e5 - - - | . . . . | . . . . | . . . .",
)
# 2 回目の終わり 2 小節。上に抜けてブレイクへつなぐ
VERSE_END = seq(
    "g5 . e5 . | c5 - . . | e5 . g5 . | c6 - . .",
    "d6 - - - | . . . . | . . . . | . . . .",
)
VERSE_MEL2 = phrase(VERSE_MEL, 0, 6) + [(b + 6, pos, length, m) for b, pos, length, m in VERSE_END]

# Stir でビブラフォンが入れる短い合いの手（8 小節）
STIR_MEL = seq(
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    "g5 . e5 . | d5 - . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    "e5 . g5 . | c6 - . . | . . . . | . . . .",
)

# Stride の合いの手（8 小節）
LICK = seq(
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | g5 . b5 . | d6 - . .",
    "c6 . a5 . | e5 - . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | b5 . d6 . | g6 - . .",
    "e6 . c6 . | g5 - . . | e5 . g5 . | c6 - . .",
    ". . . . | . . . . | . . . . | . . . .",
)

# Dawn でカリンバが鳴らす、フックの頭（8 小節）
DAWN_MEL = seq(
    "e4 . . . | . . . . | g4 . . . | . . . .",
    "a4 . . . | . . . . | . . . . | . . . .",
    "g4 . . . | . . . . | e4 . . . | . . . .",
    "d4 . . . | . . . . | . . . . | . . . .",
    "e4 . . . | g4 . . . | a4 . . . | . . . .",
    "c5 . . . | . . . . | a4 . . . | . . . .",
    "g4 . . . | . . . . | d4 . . . | . . . .",
    "b4 . . . | . . . . | . . . . | . . . .",
)

# 最後の 4 小節でカリンバが鳴らす、上っていく締めくくり
OUTRO_MEL = seq(
    "e4 . . . | g4 . . . | a4 . . . | c5 . . .",
    "b4 . . . | . . . . | g4 . . . | . . . .",
    "e4 . . . | g4 . . . | c5 . . . | e5 . . .",
    "d5 . . . | . . . . | . . . . | . . . .",
)

# ビルド（8 小節）。8 分の分散和音が 1 小節ごとに上がり、後半は 16 分になる
BUILD_MEL = seq(
    "a4 . c5 . | e5 . c5 . | a4 . c5 . | e5 . g5 .",
    "b4 . d5 . | g5 . d5 . | b4 . d5 . | g5 . b5 .",
    "c5 . e5 . | a5 . e5 . | c5 . e5 . | a5 . c6 .",
    "e5 . g5 . | c6 . g5 . | e5 . g5 . | c6 . e6 .",
    "a5 c6 a5 c6 | e6 c6 a5 c6 | a5 c6 a5 c6 | e6 c6 f6 c6",
    "b5 d6 b5 d6 | g6 d6 b5 d6 | b5 d6 b5 d6 | g6 d6 g6 d6",
    "d6 g6 d6 g6 | c6 g6 c6 g6 | d6 g6 d6 g6 | c6 g6 c6 g6",
    "d6 g6 d6 g6 | b5 g6 b5 g6 | g6 . . . | . . . .",
)

ARP16 = [0, 2, 1, 2, 3, 2, 1, 2, 0, 2, 1, 2, 3, 2, 1, 4]  # プラックの 16 分。和音の何番目の音か
ACCENTS = {0, 3, 6, 8, 11, 14}

KALIMBA_STIR = fig("0 . 2 . | 1 . 3 . | 2 . 4 . | 3 . 1 .")  # 8 分で上っていく分散和音
# Wake（8 小節）。ビブラフォンのメロディが休む拍に答える
KALIMBA_WAKE = [
    fig(". . . . | . . . . | 1 . 2 . | . . . ."),
    fig(". . . . | 0 . 2 . | . . . . | . . . ."),
    fig(". . . . | . . . . | 1 . 3 . | . . . ."),
    fig(". . . . | . . . . | . . . . | 2 . 4 ."),
    fig(". . . . | . . . . | 1 . 2 . | . . . ."),
    fig(". . . . | 0 . 2 . | . . . . | . . . ."),
    fig(". . . . | . . . . | . . . . | . . . ."),
    fig(". . . . | 0 . 1 . | 2 . 3 . | 4 . . ."),
]
# マリンバの 8 分の刻み（2 小節でひと回り）
MARIMBA_FIG = [fig("0 . 1 . | 2 . 1 . | 0 . 1 . | 2 . 3 ."), fig("0 . 1 . | 2 . 1 . | 0 . 1 . | 2 . 3 2")]


# ================================================================ リズムの骨組み

KICK4 = set(bars((WAKE, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO + 4))) | set(BUILD_HEAD)


def kick_steps(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。"""
    if STIR + 4 <= bar < WAKE:
        hits = [0, 8]  # 起き抜け: 1 拍目と 3 拍目だけ
    elif bar in KICK4:
        hits = [0, 4, 8, 12]
    else:
        hits = []
    return [s for s in hits if s < hole(bar)]


# (小節, 16 分位置)。最後の和音の頭でも 1 発鳴らす
KICKS = [(b, s) for b in range(BARS) for s in kick_steps(b)] + [(BARS, 0)]
KICK_BEATS = [b * 4 + s / 4 for b, s in KICKS]


def sidechain(depth: float, release: float = 0.6) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """ピッチが急降下するサイン波の胴鳴りに、909 のクリックを重ねたキック。起き抜けの場面では角を取る。"""
    n = int(0.36 * SR)
    t = np.arange(n) / SR
    freq = 49.0 + 120.0 * np.exp(-t / 0.045) + 500.0 * np.exp(-t / 0.006)
    body = saturate(sine(freq, n) * np.exp(-t / 0.13), 1.5)
    body = bell(body, 280.0, -4.0, 0.9)  # 箱鳴りする帯域を抑える
    click = hp(load("One Shots/Drums/Kick/Kick 909 Click Layer.wav").mean(axis=1), 900.0)
    hit = body.copy()
    add(hit, click, 0, 0.6)
    hit = fade(hp(hit, 28.0), 0.0003, 0.05)
    hit = soft_clip(hit, 0.8 * np.abs(hit).max())  # 頭の突出を丸める
    soft = fade(lp(hit, 1500.0), 0.0003, 0.05)
    out = np.zeros(N)
    for b, s in KICKS:
        if b < WAKE or b >= BARS:  # Stir と最後の和音
            add(out, soft, b * BAR + s * S16, db(-8.0))
            continue
        # ドロップに向けて少しずつ大きくする（dB）
        if b in DROPS:
            level = 0.0
        elif GROOVE <= b < BREAK2:
            level = -1.0
        elif b < BREAK1:  # Wake は前半を抑え、後半で少し上げる
            level = -6.0 if b < WAKE + 8 else -4.0
        else:  # ビルド、Out the Door
            level = -2.0 if b >= OUTRO else -3.0
        add(out, hit, b * BAR + s * S16, db(level))
    return stereo(out)


def clap() -> np.ndarray:
    """2 拍目と 4 拍目。VCSL の手拍子（4 種を順に使う）に、スネアを薄く重ねる。"""
    claps = [fade(attack(load(f"{STRUCK}Claps/Clap_rr{i}.wav"))[: int(0.30 * SR)], 0, 0.08) for i in (1, 2, 3, 4)]
    snare = fade(hp(load(CHILL + "Beat A Hit-04.wav")[: int(0.25 * SR)], 200.0), 0, 0.08)
    out = np.zeros((N, 2))
    for b in bars((WAKE + 4, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO + 4)) + BUILD_HEAD:
        for k, pos in enumerate((4, 12)):
            if pos < hole(b):
                start = b * BAR + pos * S16
                add(out, claps[(2 * b + k) % 4], start, 0.9)
                add(out, snare, start, 0.45 if b in DROPS else 0.25)
    wet = reverb(out, rt60=0.9, predelay=0.012, bright=0.6, lowcut=500.0, seed=11)
    return hp(out + wet * db(-11), 180.0)


def hats() -> np.ndarray:
    """IDM キットのハイハット。4 つ打ちの場面は 16 分と裏拍のオープン（Wake の前半はオープンなし）。

    ビルドの前半と、リズムが抜けたあとの終わりは 8 分だけ。
    """
    rng = np.random.default_rng(2)
    kit = IDM + "Kit 03 140bpm/Base Kit/Drums/Hits/"
    closed = fade(attack(load(kit + "K03DHit-10.wav"))[: int(0.07 * SR)], 0, 0.03)
    tick = fade(attack(load(kit + "K03DHit-12.wav"))[: int(0.05 * SR)], 0, 0.02)
    opened = fade(load(CHILL + "Beat A Hit-05.wav")[: int(0.22 * SR)], 0, 0.08)
    loop16 = np.zeros((4 * BAR, 2))
    loop8 = np.zeros((4 * BAR, 2))
    loop_open = np.zeros((4 * BAR, 2))
    velocity = [0.55, 0.28, 0.0, 0.34]  # 裏拍（オープンハットの位置）は空ける
    for i in range(64):
        v = velocity[i % 4] * rng.uniform(0.85, 1.1)
        if v > 0:
            add(loop16, tick if i % 2 else closed, i * S16 + int(rng.uniform(0, 0.002) * SR), v)
        if i % 2 == 0:
            add(loop8, closed, i * S16, (0.6 if i % 4 == 0 else 0.4) * rng.uniform(0.9, 1.05))
        if i % 4 == 2:
            add(loop_open, opened, i * S16, 0.8 * rng.uniform(0.92, 1.05))
    full = bars((WAKE + 8, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO + 4))
    out = place(split(pan(mono(loop8), 0.18)), bars((OUTRO + 4, BARS)) + BUILD_HEAD)
    out += place(split(pan(mono(loop16), 0.18)), bars((WAKE, WAKE + 8)) + full)
    out += place(split(pan(mono(loop_open), -0.12)), full)
    level = steps((WAKE, WAKE + 8, 0.85), (WAKE + 8, BREAK1, 0.85), (BUILD1, BUILD1 + 4, 0.8),
                  (DROP1, GROOVE, 1.0), (GROOVE, BREAK2, 0.9), (BUILD2, BUILD2 + 4, 0.8), (DROP2, OUTRO, 1.0),
                  (OUTRO, OUTRO + 4, 0.8), (OUTRO + 4, BARS, 0.6, 0.15))
    return shelf(hp(out * gap(), 500.0), 9000.0, 3.0) * level[:, None]


def shaker() -> np.ndarray:
    """VCSL のシェイカーの 16 分（振り下ろしと振り上げを交互に）。Go 1 の後半からタンバリンが 2・4 拍に入る。"""
    rng = np.random.default_rng(3)
    small = STRUCK + "Shaker, Small/Mid_ShakerLowFaster_"
    down = [load(f"{small}Down_rr{i}.wav") for i in (1, 2)]
    up = [load(f"{small}Up_rr{i}.wav") for i in (1, 2)]
    tamb = fade(attack(load(STRUCK + "Tambourine 1/Tamb1_Hit_v1_rr1_Mid.wav"))[: int(0.28 * SR)], 0, 0.12)
    loop_shaker = np.zeros((4 * BAR, 2))
    loop_tamb = np.zeros((4 * BAR, 2))
    for i in range(64):
        hit = (up if i % 2 else down)[(i // 2) % 2]
        # 振り始めの音を残したまま、いちばん強い所を拍に合わせる
        add(loop_shaker, hit, i * S16 - onset(hit) + int(rng.uniform(0, 0.003) * SR),
            [0.9, 0.4, 0.7, 0.45][i % 4] * rng.uniform(0.85, 1.1))
        if i % 8 == 4:
            add(loop_tamb, tamb, i * S16, 0.8 * rng.uniform(0.92, 1.05))
    out = place(split(pan(mono(loop_shaker), 0.3)), bars((WAKE, BREAK1), (DROP1 + 4, BREAK2), (DROP2, OUTRO + 4)))
    out[WAKE * BAR : (WAKE + 8) * BAR] *= 0.8  # Wake の前半は少し小さく
    out += place(split(pan(mono(loop_tamb), -0.25)), bars((DROP1 + 8, GROOVE), (DROP2, OUTRO))) * 0.7
    return shelf(hp(out * gap(), 1500.0), 9000.0, 2.0)


# 木と皮の合いの手（2 小節でひと回り）:
# (素材, 使う長さ（秒）, 定位, 強さ, 加わる段階, 偶数小節, 奇数小節)
# 段階 0 は Stir から、1 は Wake から、2 はドロップと Stride だけ
PERC = [
    (STRUCK + "Woodblock/wood_click_mp.wav", 0.25, -0.35, 0.8, 0,
     ". . . x | . . . . | . . x . | . . . .", ". . . x | . . . . | . x . . | . . x ."),
    (STRUCK + "Claves/Claves1_Hit_v2_rr1_Mid.wav", 0.25, 0.4, 0.55, 0,
     ". . . . | . . x . | . . . . | . . . .", ". . . . | . . x . | . . . . | . x . ."),
    (BONGOS + "BongoH_Hit1_v2_rr1_Mid.wav", 0.35, 0.25, 0.7, 1,
     ". . . . | . . . . | . . . x | . x . .", ". . . . | . . . . | . . . . | . . x x"),
    (BONGOS + "BongoL_Hit1_v2_rr1_Mid.wav", 0.4, -0.2, 0.7, 1,
     ". . . . | . . . . | . . . . | . . x .", ". . x . | . . . . | . . . . | . . . ."),
    (CONGA + "Single_Hit_02.wav", 0.2, 0.1, 0.6, 2,
     ". . . . | . x . . | . . . . | . . . .", ". . . . | . . . . | . . . x | . . . ."),
]


def perc() -> np.ndarray:
    """ウッドブロック、クラベス、ボンゴ、コンガのコツコツした合いの手。"""
    where = [
        bars((STIR, BREAK1), (DROP1, BREAK2), (DROP2, BARS)) + BUILD_HEAD,
        bars((WAKE, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO + 4)),
        bars((DROP1, BREAK2), (DROP2, OUTRO)),
    ]
    out = np.zeros((N, 2))
    for path, seconds, position, level, stage, even, odd in PERC:
        hit = pan(mono(fade(attack(load(path))[: int(seconds * SR)], 0, 0.05)), position)
        rows = [cells(even), cells(odd)]
        for b in where[stage]:
            for pos, c in enumerate(rows[b % 2]):
                if c == "x" and pos < hole(b):
                    add(out, hit, b * BAR + pos * S16, level)
    out = hp(out, 250.0)
    wet = reverb(out, rt60=1.0, predelay=0.01, bright=0.55, lowcut=400.0, seed=14)
    return out + wet * db(-14)


def beat_loop(path: str, n_bars: int, bpm: float = 120.0) -> np.ndarray:
    """パックのビートのループを、曲のテンポで n_bars 小節の長さにして返す。"""
    n = int(round(n_bars * 4 * 60.0 / bpm * SR))
    x = np.zeros((n, 2))
    add(x, load(path)[:n], 0)
    return x if n == n_bars * BAR else reslice(x, n_bars, BAR)


def loop() -> np.ndarray:
    """パックのビートのループを高域だけにして、ドラムの上に薄く重ねる。"""
    found_a = hp(beat_loop(FOUND + "120bpm/FS_ProcessABeat_120-08.wav", 1), 1500.0, order=4)
    found_b = hp(beat_loop(FOUND + "125bpm/FS_ProcessBBeat_125-06.wav", 1, 125.0), 900.0, order=4)
    idm = hp(beat_loop(IDM + "Kit 02 120bpm/Alternate/Beats/K02AltBeat120-07.wav", 1), 700.0, order=4)
    out = place([found_a], bars((WAKE, BREAK1), (OUTRO, OUTRO + 4))) * 0.7
    out[WAKE * BAR : (WAKE + 8) * BAR] *= 0.6  # Wake の前半は小さく
    out += place([found_b], bars((DROP1, GROOVE), (DROP2, OUTRO)))
    out += place([idm], bars((GROOVE, BREAK2), (DROP2 + 8, OUTRO))) * 0.7
    out = out * gap()
    out = soft_clip(out, 0.5 * np.abs(out).max())
    return out * sidechain(0.35, 0.4)


def fills() -> np.ndarray:
    """ビルドの後半のスネアロールと、抜きに入れるフィル。タムの代わりにボンゴとコンガを使う。"""
    snare = fade(load(CHILL + "Beat A Hit-04.wav")[: int(0.22 * SR)], 0, 0.08)
    clp = fade(attack(load(f"{STRUCK}Claps/Clap_rr5.wav"))[: int(0.18 * SR)], 0, 0.06)
    tom_hi = fade(attack(load(BONGOS + "BongoH_Hit1_v3_rr1_Mid.wav"))[: int(0.30 * SR)], 0, 0.1)
    tom_mid = fade(attack(load(BONGOS + "BongoL_Hit1_v3_rr1_Mid.wav"))[: int(0.34 * SR)], 0, 0.1)
    tom_low = fade(attack(load(CONGA + "Single_Hit_08.wav"))[: int(0.34 * SR)], 0, 0.1)
    out = np.zeros((N, 2))

    def roll(start_bar: int, intense: bool) -> None:
        # 4 分 → 8 分 → 16 分 → 32 分と細かくしながら音量とピッチを上げていく。最後の 1 拍は空ける
        hits = []
        for bar, div in enumerate((4, 8, 16, 32)):
            count = div if bar < 3 else div * 3 // 4
            hits += [bar * 16 + i * 16 / div for i in range(count)]
        for pos in hits:
            prog = pos / 64.0
            vel = (0.3 + 0.7 * prog**1.5) * (1.0 if (pos * 2) % 2 == 0 else 0.8)
            start = start_bar * BAR + int(pos * S16)
            add(out, repitch(snare, 4.0 * prog**2), start, vel)
            if prog > 0.5 and (intense or prog > 0.75) and pos % 2 == 0:
                add(out, clp, start, vel * 0.5)

    roll(BUILD1 + 4, intense=False)
    roll(BUILD2 + 4, intense=True)

    def snare_fill(bar: int, positions: list[int]) -> None:
        for k, pos in enumerate(positions):
            add(out, snare, bar * BAR + pos * S16, 0.45 + 0.5 * k / max(1, len(positions) - 1))

    def tom_fill(bar: int, long: bool, level: float = 0.5) -> None:
        hits = [(8, tom_hi, -0.3), (10, tom_hi, -0.3), (11, tom_mid, 0.0), (13, tom_mid, 0.0),
                (14, tom_low, 0.3), (15, tom_low, 0.3)]
        if not long:
            hits = [(12, tom_hi, -0.3), (13, tom_mid, 0.0), (14, tom_low, 0.3), (15, tom_low, 0.3)]
        for pos, tom, position in hits:
            add(out, pan(mono(tom), position), bar * BAR + pos * S16, level)

    tom_fill(STIR + 7, long=False, level=0.3)
    tom_fill(WAKE + 15, long=True)
    snare_fill(DROP1 + 7, [12, 13, 14, 15])
    tom_fill(DROP1 + 15, long=False)
    snare_fill(DROP1 + 15, [14, 15])
    tom_fill(GROOVE + 7, long=True)
    snare_fill(GROOVE + 7, [12, 14])
    snare_fill(DROP2 + 7, [12, 13, 14, 15])
    tom_fill(DROP2 + 15, long=False)
    snare_fill(DROP2 + 15, [14, 15])
    tom_fill(OUTRO + 3, long=False)

    wet = reverb(out, rt60=1.3, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 160.0)


# ================================================================ ベース


def sub() -> np.ndarray:
    x = np.zeros(N)
    for b in range(BARS + TAIL):  # 小節ごとに位相を 0 から始めて、同じ小節が同じ波形になるようにする
        x[b * BAR : (b + 1) * BAR] = fade(sine(midi_hz(chord(b).sub), BAR), 0.004, 0.004)
    x = saturate(x * 0.9, 1.4)
    level = steps((STIR + 4, WAKE, 0.5), (WAKE, WAKE + 8, 0.6), (WAKE + 8, BREAK1, 0.75),
                  (BUILD1, BUILD1 + 4, 0.8), (DROP1, GROOVE, 1.0),
                  (GROOVE, BREAK2, 0.9), (BUILD2, BUILD2 + 4, 0.8), (DROP2, OUTRO, 1.0), (OUTRO, OUTRO + 4, 0.9),
                  (OUTRO + 4, BARS, 0.5), (BARS, BARS + TAIL, 0.5, 0.0))
    x = hp(lp(x * level, 180.0), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.96, release=0.5, curve=1.6)
    return stereo(x) * gap()


def bass() -> np.ndarray:
    """裏拍で鳴る中域のベース。裏拍の音の直後に 16 分をもう 1 つ重ねて跳ねさせる。

    Go 2 では小節の最後でオクターブ上に跳ねる。
    """

    def tone_(freq: float, gate_n: int, vel: float) -> np.ndarray:
        n = gate_n + int(0.08 * SR)
        t = np.arange(n) / SR
        x = saw(freq, n) * 0.7 + saw(freq * 2.0, n, 0.3) * 0.3 + square(freq, n, 0.1) * 0.35
        x = svf(x, 220.0 + 1500.0 * vel * np.exp(-t / 0.085), q=1.3, poles=4)
        return x * adsr(n, gate_n, 0.003, 0.14, 0.45, 0.04) * vel

    # 1 小節の弾き方: {16 分位置: (強さ, 16 分での長さ)}。2 つ続く所は、前の音を短く切る
    patterns = {
        "plain": {2: (1.0, 1.6), 6: (1.0, 0.9), 7: (0.9, 0.8), 10: (1.0, 1.6), 14: (1.0, 0.9), 15: (0.9, 0.8)},
        "busy": {2: (1.0, 0.9), 3: (0.85, 0.8), 6: (1.0, 0.9), 7: (0.9, 0.8), 10: (1.0, 1.6), 14: (1.0, 0.9),
                 15: (0.9, 0.8)},
        "jumpy": {2: (1.0, 0.9), 3: (0.85, 0.8), 6: (1.0, 0.9), 7: (0.9, 0.8), 10: (1.0, 0.9), 11: (0.9, 0.8),
                  14: (0.8, 1.6)},  # 14 はオクターブ上
    }

    @lru_cache(maxsize=None)
    def one_bar(root: int, kind: str) -> np.ndarray:
        seg = np.zeros(BAR + 2 * S16)
        for pos, (vel, length) in patterns[kind].items():
            up = kind == "jumpy" and pos == 14
            add(seg, tone_(midi_hz(root + (12 if up else 0)), int(length * S16), vel), pos * S16)
        return seg

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b in DROPS:
            kind = "jumpy" if b >= DROP2 else "busy"
        elif WAKE <= b < BREAK1 or GROOVE <= b < BREAK2 or b in BUILD_HEAD or OUTRO <= b < OUTRO + 4:
            kind = "plain"
        else:
            continue
        add(out, one_bar(chord(b).sub + 12, kind), b * BAR)
    out = out * gap()
    cutoff = automate([(0, 700), (WAKE, 700), (WAKE + 8, 1000), (BUILD1, 900), (BUILD1 + 4, 1600), (DROP1, 1600),
                       (DROP1 + 0.01, 5000), (GROOVE, 5000), (GROOVE + 0.01, 1800), (BREAK2, 2400),
                       (BUILD2, 1000), (BUILD2 + 4, 1800), (DROP2, 1800), (DROP2 + 0.01, 6500), (OUTRO, 6500),
                       (OUTRO + 4, 900), (BARS + TAIL, 900)], log=True)
    out = svf(out, cutoff, q=0.8)
    out = saturate(hp(out, 110.0), 1.6)
    return out * sidechain(0.7, 0.45)


# ================================================================ 上モノ


def chords() -> np.ndarray:
    """スーパーソウの和音。ドロップではサイドチェインで大きくうねらせ、ほかの場面ではこもらせて下に敷く。"""
    rng = np.random.default_rng(5)
    n = BAR + int(0.2 * SR)
    env = adsr(n, BAR - int(0.02 * SR), 0.012, 0.5, 0.85, 0.07)[:, None]
    segments = {}
    for name, c in CHORDS.items():
        seg = np.zeros((n, 2))
        for i, m in enumerate(c.pad + c.top):
            f = midi_hz(m)
            x = supersaw(f, n, rng, 24.0, 1.0) * 0.45
            # 左右それぞれに別の位相・デチューンの層を置いて広がりを出す
            x[:, 0] += supersaw(f, n, rng, 27.0, 0.0)[:, 0] * 0.9
            x[:, 1] += supersaw(f, n, rng, 21.0, 0.0)[:, 1] * 0.9
            seg += x * env * (1.0 if i < 4 else 0.7)
        segments[name] = seg
    out = np.zeros((N, 2))
    for b in bars((WAKE, BREAK1), (BUILD1, BREAK2), (BUILD2, BARS)):
        add(out, segments[PROG[b]], b * BAR)
    cutoff = automate([(0, 600), (WAKE, 600), (BREAK1, 1000), (BUILD1, 450), (DROP1 - 0.25, 6000),
                       (DROP1, 11000), (GROOVE, 11000), (GROOVE + 0.01, 1000), (BREAK2, 1300), (BUILD2, 500),
                       (DROP2 - 0.25, 7000), (DROP2, 13000), (OUTRO, 13000), (OUTRO + 0.01, 3000), (BARS, 500),
                       (BARS + TAIL, 500)], log=True)
    level = steps((WAKE, WAKE + 8, 0.22), (WAKE + 8, BREAK1, 0.32), (BUILD1, DROP1 - 0.25, 0.35, 0.9),
                  (DROP1 - 0.25, DROP1, 0.9), (DROP1, GROOVE, 1.0), (GROOVE, BREAK2, 0.42),
                  (BUILD2, DROP2 - 0.25, 0.4, 0.95), (DROP2 - 0.25, DROP2, 0.95), (DROP2, OUTRO, 1.0),
                  (OUTRO, BARS, 0.5, 0.2))
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    for b in (DROP1 - 1, DROP2 - 1):  # ドロップ直前の 1 拍は空ける
        out[b * BAR + 3 * BEAT : (b + 1) * BAR] *= np.linspace(1, 0, BEAT)[:, None] ** 4
    air = hp(noise(N, 6), 6000.0) * (level * np.minimum(1.0, cutoff / 9000.0))[:, None] * 0.05
    out = (hp(out, 170.0) + air) * gap()
    out = out * sidechain(0.85, 0.62)
    out = soft_clip(out, 0.5 * np.abs(out).max())
    wet = reverb(out, rt60=2.2, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return out + wet * db(-13)


def lead() -> np.ndarray:
    """ドロップのフック。スーパーソウの短い音に、FM ピアノを同じ高さで重ねて立ち上がりを付ける。"""
    rng = np.random.default_rng(7)

    def voice(m: int, gate_n: int) -> np.ndarray:
        f = midi_hz(m)
        n = gate_n + int(0.25 * SR)
        t = np.arange(n) / SR
        x = supersaw(f, n, rng, 14.0, 0.8)
        x += stereo(square(f, n, rng.random(), 0.35)) * 0.2
        x += stereo(sine(f, n)) * 0.12
        x = svf(x, 4200.0 + 6000.0 * np.exp(-t / 0.18), q=0.8)
        x = x * adsr(n, gate_n, 0.004, 0.18, 0.65, 0.07)[:, None]
        # FM ピアノは左右で 4 セントずつずらして広げる
        left, right = (tone(FM_PIANO, m + d, "vl3", 60, n, 0.08)[:, 0] for d in (0.04, -0.04))
        k = min(len(left), len(right))
        add(x, np.stack([left[:k], right[:k]], axis=1), 0, 0.9)
        return x

    out = np.zeros((N, 2))
    for drop, notes in ((DROP1, HOOK), (DROP2, HOOK2)):
        lay(out, PICKUP, voice, drop - 1, gain=0.9, gate=0.92)
        lay(out, notes, voice, drop, gate=0.92)
    lay(out, phrase(HOOK2, 8, 16), voice, DROP2 + 8, shift=12, gain=0.28, gate=0.92)  # 最後の 8 小節は上にも重ねる
    out = hp(out, 250.0)
    out = out * sidechain(0.4, 0.5)
    out = soft_clip(out, 0.5 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.38, 5000.0) * db(-12)
    wet = reverb(out, rt60=2.6, predelay=0.03, bright=0.5, lowcut=400.0, seed=22)
    return shelf(out + wet * db(-11), 9000.0, 2.0)


@lru_cache(maxsize=None)
def pluck_note(m: int, vel: float) -> np.ndarray:
    freq = midi_hz(m)
    n = int(0.42 * SR)
    t = np.arange(n) / SR
    x = saw(freq, n) + saw(freq * 1.006, n, 0.37) + square(freq / 2.0, n, 0.2) * 0.6
    x = svf(x, 350.0 + 5200.0 * vel * np.exp(-t / 0.06), q=1.6, poles=4)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.13) * vel


def pluck() -> np.ndarray:
    """ビルドで上っていく分散和音と、ドロップの後半と Stride の 16 分のアルペジオ。"""
    out = np.zeros(N)
    for build in (BUILD1, BUILD2):
        for b, pos, _, m in BUILD_MEL:
            add(out, pluck_note(m, 1.0 if pos % 4 == 0 else 0.7), (build + b) * BAR + pos * S16)
    for b in bars((DROP1 + 8, BREAK2), (DROP2, OUTRO)):
        arp = chord(b).arp
        for pos in range(hole(b)):
            add(out, pluck_note(arp[ARP16[pos]], 1.0 if pos in ACCENTS else 0.5), b * BAR + pos * S16)
    out = stereo(out)
    cutoff = automate([(0, 700), (BUILD1, 700), (DROP1, 6000), (DROP1 + 8, 7000), (GROOVE, 9000), (BREAK2, 5000),
                       (BUILD2, 800), (DROP2, 7000), (OUTRO, 9000), (BARS + TAIL, 9000)], log=True)
    level = steps((BUILD1, DROP1, 0.5, 1.0), (DROP1 + 8, GROOVE, 0.6), (GROOVE, BREAK2, 1.0),
                  (BUILD2, DROP2, 0.5, 1.0), (DROP2, OUTRO, 0.5))
    out = svf(out, cutoff, q=0.9) * level[:, None]
    out = hp(out, 220.0)
    out = out * sidechain(0.45, 0.5)
    out = soft_clip(out, 0.65 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.45, 3500.0) * db(-9)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.45, lowcut=400.0, seed=23)
    return out + wet * db(-12)


def piano() -> np.ndarray:
    """アップライトピアノ。Stir と終わりは小節の頭に 1 回、ブレイクでは 1 小節に 3 回弾く。"""
    out = np.zeros((N, 2))

    def strike(bar: int, pos: int, notes: list[int], vel: float) -> None:
        start = bar * BAR + pos * S16
        for i, m in enumerate(notes):  # 下の音から少しずつずらして弾く
            add(out, piano_note(m, BAR - pos * S16), start + i * int(0.007 * SR), vel)

    def comp(bar: int, soft: float = 1.0) -> None:
        c = chord(bar)
        strike(bar, 0, [c.sub, c.sub + 12] + c.pad, soft)
        strike(bar, 6, c.pad, 0.6 * soft)
        strike(bar, 12, c.pad, 0.7 * soft)

    for b in bars((STIR, WAKE), (OUTRO + 4, BARS)):
        strike(b, 0, [chord(b).sub + 12] + chord(b).pad, 0.6)
    for b in bars((BREAK1, BUILD1), (BREAK2, BUILD2)):
        comp(b)
    for b in BUILD_HEAD:  # ビルドの前半で弱めていく
        comp(b, soft=1.0 - 0.2 * (b % 4))
    # 最後は C の和音を長く鳴らして終わる
    for i, m in enumerate([36, 48, 55, 60, 64, 67, 74]):
        add(out, piano_note(m, int(3.5 * BAR)), BARS * BAR + i * int(0.012 * SR), 0.6)
    out = hp(out, 70.0)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=2.8, predelay=0.025, bright=0.45, lowcut=300.0, seed=24)
    return shelf(out + wet * db(-12), 6000.0, 1.5)


def kalimba() -> np.ndarray:
    """カリンバ。Dawn でフックの頭を鳴らし、Stir と Stride では 8 分の分散和音、ブレイクではフックを弾く。"""
    rng = np.random.default_rng(31)
    out = np.zeros((N, 2))

    def voice(m: int, gate_n: int = 0) -> np.ndarray:
        return kalimba_note(m) * rng.uniform(0.88, 1.0)

    def figure(bar: int, steps_: list[tuple[int, int]], gain: float) -> None:
        for pos, i in steps_:
            if pos < hole(bar):
                add(out, voice(chord(bar).kal[i]), bar * BAR + pos * S16 + int(rng.uniform(0, 0.004) * SR),
                    gain * (1.0 if pos % 4 == 0 else 0.8))

    lay(out, DAWN_MEL, voice, DAWN)
    for b in bars((STIR, WAKE)):
        figure(b, KALIMBA_STIR, 1.0)
    for b in bars((WAKE, BREAK1)):
        figure(b, KALIMBA_WAKE[b % 8], 0.8)
    lay(out, phrase(HOOK, 0, 8), voice, BREAK1, shift=-12)
    lay(out, phrase(HOOK, 8, 16), voice, BREAK2, shift=-12)
    for build in (BUILD1, BUILD2):
        lay(out, phrase(BUILD_MEL, 0, 4), voice, build, shift=-12, gain=0.8)
    for b in bars((GROOVE, BREAK2), (OUTRO, OUTRO + 4)):
        figure(b, KALIMBA_STIR, 0.9)
    lay(out, OUTRO_MEL, voice, OUTRO + 4)
    for i, m in enumerate((72, 76)):  # 最後の和音
        add(out, voice(m), BARS * BAR + i * S16)
    out = pan(mono(out), 0.2) * 0.6 + out * 0.4
    out = hp(out, 250.0)
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0) * db(-11)
    wet = reverb(out, rt60=2.2, predelay=0.02, bright=0.55, lowcut=400.0, seed=32)
    return out + wet * db(-10)


def marimba() -> np.ndarray:
    """マリンバの 8 分の刻み。左右の手を左右に振り分ける。"""
    out = np.zeros((N, 2))
    level = {**{b: 1.0 for b in bars((WAKE, BREAK1), (GROOVE, BREAK2))},
             **{b: 0.55 for b in bars((DROP2, OUTRO + 4))}}
    for b, gain in level.items():
        for pos, i in MARIMBA_FIG[b % 2]:
            if pos < hole(b):
                hit = pan(mono(marimba_note(chord(b).mar[i])), 0.6 if (pos // 2) % 2 else -0.6)
                add(out, hit, b * BAR + pos * S16, gain * (1.0 if pos % 4 == 0 else 0.75))
    out = hp(out, 180.0)
    out = out * sidechain(0.3, 0.4)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.5, lowcut=400.0, seed=33)
    return out + wet * db(-14)


def vibes() -> np.ndarray:
    """ビブラフォン。Wake のメロディ、Stir と Stride の合いの手、2 回目のブレイクのフック。"""
    out = np.zeros((N, 2))
    lay(out, STIR_MEL, vibes_note, STIR, gain=0.7)
    lay(out, VERSE_MEL, vibes_note, WAKE)
    lay(out, VERSE_MEL2, vibes_note, WAKE + 8)
    lay(out, LICK, vibes_note, GROOVE, gain=0.9)
    lay(out, phrase(HOOK, 8, 16), vibes_note, BREAK2, gain=0.6)
    for i, m in enumerate((60, 64, 67, 72)):  # 最後の和音
        add(out, vibes_note(m, 2 * BAR), BARS * BAR + i * int(0.02 * SR), 0.6)
    out = pan(mono(out), -0.25) * 0.5 + out * 0.5
    tremolo = 1.0 - 0.15 * (0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * np.arange(N) / SR))  # 羽根の回る揺れ
    out = hp(out, 250.0) * tremolo[:, None]
    out = out + delay(out, 3 * S16 / SR, 0.35, 4500.0) * db(-12)
    wet = reverb(out, rt60=2.6, predelay=0.03, bright=0.5, lowcut=400.0, seed=34)
    return out + wet * db(-10)


def glock() -> np.ndarray:
    """グロッケン。ブレイクのフックを 1 オクターブ上で弾き、Wake の 2 回目とドロップではメロディに重なる。

    Dawn ではカリンバの 2 オクターブ上を小さく鳴らす。
    """
    out = np.zeros((N, 2))
    lay(out, DAWN_MEL, glock_note, DAWN, shift=24, gain=0.3)
    lay(out, VERSE_MEL2, glock_note, WAKE + 8, shift=12, gain=0.55)
    lay(out, phrase(HOOK, 0, 8), glock_note, BREAK1, shift=12)
    lay(out, phrase(HOOK, 8, 16), glock_note, DROP1 + 8, shift=12, gain=0.5)
    lay(out, phrase(HOOK, 8, 16), glock_note, BREAK2, shift=12)
    lay(out, HOOK2, glock_note, DROP2, shift=12, gain=0.5)
    for i, m in enumerate((84, 88, 91, 96)):  # 最後の和音を下から転がす
        add(out, glock_note(m), BARS * BAR + i * S16, 0.6)
    out = pan(mono(out), 0.3) * 0.5 + out * 0.5
    out = hp(out, 600.0)
    out = out + delay(out, 3 * S16 / SR, 0.4, 6000.0) * db(-11)
    wet = reverb(out, rt60=3.0, predelay=0.03, bright=0.55, lowcut=500.0, seed=35)
    return out + wet * db(-9)


WHITE = [m for m in range(36, 109) if m % 12 in (0, 2, 4, 5, 7, 9, 11)]  # C メジャーの音


def harp() -> np.ndarray:
    """ハープ。Dawn のゆっくりした分散和音、場面の頭へ駆け上がるグリッサンド、2 回目のブレイクの分散和音。"""
    out = np.zeros((N, 2))

    def pluck_(m: int, start: int, vel: float) -> None:
        add(out, pan(mono(harp_note(m)), float(np.clip((m - 66) / 30.0, -0.6, 0.6))), start, vel)

    def gliss(end_bar: int, low: int, high: int, beats: float, level: float) -> None:
        """白鍵を low から high まで駆け上がり、end_bar の頭に着く。"""
        scale = [m for m in WHITE if low <= m <= high]
        span = int(beats * BEAT)
        for k, m in enumerate(scale):
            pluck_(m, end_bar * BAR - span + span * k // len(scale), level * (0.45 + 0.55 * k / len(scale)))

    for b in (DAWN, DAWN + 2, DAWN + 4):  # 2 小節の和音を、2 拍に 1 音ずつ上る
        c = chord(b)
        for k, m in enumerate([c.sub + 24, c.pad[1], c.pad[2], c.pad[3]]):
            pluck_(m, b * BAR + k * 2 * BEAT, 1.0)
    for k, m in enumerate([55, 60, 62]):
        pluck_(m, (DAWN + 6) * BAR + k * 2 * BEAT, 1.0)
    for b in bars((BREAK2, BUILD2)):  # 8 分の分散和音
        c = chord(b)
        for k, m in enumerate([c.sub + 24, c.pad[1], c.pad[2], c.pad[3], c.top[0], c.top[1], c.top[0], c.pad[3]]):
            pluck_(m, b * BAR + k * 2 * S16, 0.8 if k == 0 else 0.6)
    gliss(STIR, 59, 84, 2.0, 0.6)
    gliss(WAKE, 55, 86, 2.0, 0.7)
    gliss(BREAK1, 64, 96, 1.5, 0.6)
    gliss(DROP1, 55, 91, 2.0, 0.6)
    gliss(BREAK2, 64, 96, 1.5, 0.6)
    gliss(DROP2, 55, 91, 2.0, 0.6)
    gliss(BARS, 48, 96, 3.0, 0.8)
    for i, m in enumerate([48, 55, 60, 64, 67, 72, 74, 76, 79, 84]):  # 最後の和音を下から転がす
        pluck_(m, BARS * BAR + i * int(0.035 * SR), 0.55)
    out = hp(out, 120.0)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=2.8, predelay=0.02, bright=0.5, lowcut=300.0, seed=36)
    return out + wet * db(-9)


def pad_chord(notes: list[int], n: int, env: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += (x + stereo(sine(f / 2.0, n)) * 0.5) * env[:, None]
    return out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((x**2).mean()))


def pad() -> np.ndarray:
    """ノコギリ波のパッドに、弓で弾いたビブラフォンを重ねる。夜明け、ブレイク、終わりの空気。"""
    rng = np.random.default_rng(13)
    n = BAR + int(1.2 * SR)
    env = adsr(n, BAR, 0.45, 1.0, 0.9, 0.5)
    segments = {name: pad_chord(c.pad, n, env, rng) for name, c in CHORDS.items()}
    out = np.zeros((N, 2))
    for b in bars((DAWN, BUILD1 + 4), (GROOVE, BUILD2 + 4), (OUTRO, BARS)):
        add(out, segments[PROG[b]], b * BAR)
    n = 3 * BAR  # 最後の C を伸ばす
    add(out, pad_chord(CHORDS["C"].pad, n, adsr(n, int(1.5 * BAR), 0.3, 1.0, 0.9, 1.6), rng), BARS * BAR)
    lfo = 1.0 + 0.25 * np.sin(2 * np.pi * np.arange(N) / (8 * BAR))
    cutoff = automate([(0, 800), (STIR, 2000), (WAKE, 1400), (BREAK1, 1600), (BUILD1, 2200), (BUILD1 + 4, 3000),
                       (GROOVE, 1400), (BREAK2, 1600), (BUILD2, 2200), (BUILD2 + 4, 3000), (OUTRO, 1800),
                       (BARS, 1200), (BARS + TAIL, 700)], log=True) * lfo
    level = automate([(0, 0.0), (1.5, 1.5), (STIR, 1.5), (STIR + 0.01, 0.9), (WAKE, 0.9), (WAKE + 0.01, 0.65),
                      (BREAK1, 0.65), (BREAK1 + 0.01, 1.0), (BUILD1, 1.0), (BUILD1 + 4, 0.0), (GROOVE, 0.0),
                      (GROOVE + 0.01, 0.3), (BREAK2, 0.3), (BREAK2 + 0.01, 1.0), (BUILD2, 1.0), (BUILD2 + 4, 0.0),
                      (OUTRO, 0.0), (OUTRO + 0.01, 0.5), (OUTRO + 4, 0.9), (BARS + TAIL, 0.9)])
    out = svf(out, cutoff, q=0.8, poles=4) * level[:, None]
    out = hp(out, 180.0)
    low = lp(out, 300.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    # 弓で弾いたビブラフォン。どの和音にも合う 4 音（E4・G4・D5・A5）を、2 小節ごとに 1 音ずつ重ねていく
    air = np.zeros((N, 2))
    drone = [(67, -0.5), (74, 0.5), (64, -0.2), (81, 0.3)]
    for k, b in enumerate(list(range(DAWN, BUILD1 + 4, 2)) + list(range(BREAK2, BUILD2 + 4, 2))
                          + list(range(OUTRO, BARS + 2, 2))):
        m, position = drone[k % 4]
        add(air, pan(mono(fade(sampled(BOWED, m, "", 72)[: int(7.0 * SR)], 0.5, 2.5)), position), b * BAR)
    air = hp(air, 250.0) * np.where(level > 0.0, np.maximum(level, 0.6), 0.0)[:, None]
    ref = slice(BREAK1 * BAR, BUILD1 * BAR)
    out = out + air * (0.8 * rms(out[ref]) / rms(air[ref]))
    wet = reverb(out, rt60=4.5, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


def birds() -> np.ndarray:
    """夜明けの鳥の声。突発的な声の少ない冒頭 80 秒を、左右で時間をずらして敷く。楽器よりずっと小さく鳴らす。"""
    seg = mono(load(BIRDS)[2 * SR : 82 * SR])
    seg = lp(hp(seg, 1500.0, order=4), 9000.0)
    # 急に大きくなる声を抑える: 短い時間の音量が、長い時間の音量の +3 dB を超えないようにする
    power = seg**2
    fast = np.sqrt(np.maximum(lp(power, 25.0, order=1), 1e-12))
    slow = np.sqrt(np.maximum(lp(power, 0.3, order=1), 1e-12))
    seg = seg * lp(np.minimum(1.0, slow * db(3.0) / fast), 40.0, order=1)
    # 80 秒を、2 秒ずつ重ねながら曲の長さまでつなぐ
    cross = 2 * SR
    ramp = np.linspace(0.0, 1.0, cross)
    seg[:cross] *= ramp
    seg[-cross:] *= ramp[::-1]
    shift = 31 * SR  # 右は 31 秒先を鳴らす
    bed = np.zeros(N + shift)
    for start in range(0, len(bed), len(seg) - cross):
        add(bed, seg, start)
    out = np.stack([bed[:N], bed[shift:]], axis=1)
    level = automate([(0, 0.0), (2, 1.0), (STIR, 1.0), (STIR + 4, 0.7), (WAKE, 0.6), (WAKE + 1, 0.35),
                      (WAKE + 8, 0.2), (BREAK1 - 0.5, 0.2), (BREAK1, 0.8), (BUILD1, 0.8), (BUILD1 + 4, 0.0),
                      (BREAK2 - 0.5, 0.0), (BREAK2, 0.8), (BUILD2, 0.8), (BUILD2 + 4, 0.0), (OUTRO, 0.0),
                      (OUTRO + 4, 0.6), (BARS, 1.0), (BARS + TAIL, 1.0)])
    out = out * level[:, None]
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.6, lowcut=1200.0, seed=37)
    return out + wet * db(-14)


# ================================================================ FX


def riser() -> np.ndarray:
    """ノイズと上昇音のライザー、場面の頭のダウンリフター、シンバルのクレッシェンド、ウィンドチャイム。"""
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tone_: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 250.0 * (48.0**p), q=2.5, mode="bp") * 2.0
        x += svf(noise(n, seed + 1), 400.0 * (30.0**p), q=0.8, mode="hp") * 0.25 * p[:, None]
        if tone_:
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

    up(STIR, 2, 0.3, 30, False)
    up(WAKE, 2, 0.5, 32, False)
    up(BREAK1, 1, 0.3, 34, False)
    up(DROP1 - 0.25, 7.75, 0.9, 36, True)
    up(DROP1 + 8, 1, 0.35, 38, False)
    up(GROOVE, 1, 0.4, 40, False)
    up(BREAK2, 2, 0.5, 42, False)
    up(DROP2 - 0.25, 7.75, 1.0, 44, True)
    up(DROP2 + 8, 1, 0.35, 46, False)
    up(OUTRO, 2, 0.5, 48, False)
    for b, lv, seed in ((BREAK1, 0.5, 50), (DROP1, 0.7, 52), (BREAK2, 0.5, 54), (DROP2, 0.7, 56), (OUTRO, 0.5, 58)):
        down(b, 4, lv, seed)
    out = hp(out, 220.0)
    # 吊りシンバルのクレッシェンド。いちばん大きくなった所で切り、ドロップ直前の 1 拍を空ける
    swell = load(STRUCK + "Suspended Cymbal 1/susCymb1_cresc_4s.wav")
    swell = hp(fade(swell[: int(np.abs(swell).max(axis=1).argmax())], 0.3, 0.02), 400.0)
    for end_bar, lv in ((WAKE, 0.25), (DROP1 - 0.25, 0.5), (DROP2 - 0.25, 0.55)):
        add(out, swell, int(end_bar * BAR) - len(swell), lv)
    # ウィンドチャイム。朝の光
    chimes = hp(fade(load(STRUCK + "Mark Trees/Legacy/windchimes_asc1.wav"), 0.05, 1.0), 2000.0)
    for b, lv in ((DAWN + 4, 0.12), (BREAK1, 0.18), (BREAK2, 0.18), (BARS, 0.18)):
        add(out, chimes, b * BAR, lv)
    wet = reverb(out, rt60=2.4, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return out + wet * db(-9)


def impact() -> np.ndarray:
    """場面の頭のシンバルとインパクト、頭に向かうリバースシンバル、フィンガーシンバル。"""
    crash = load(CHILL + "Electro A Hit-15.wav")
    slam = load("One Shots/FX/Impact Slam.wav")[: int(3.0 * SR)]
    ting = hp(fade(load(STRUCK + "Finger Cymbals/Fing_Cymb.wav"), 0, 0.3), 1500.0)
    dry = np.zeros((N, 2))
    for b, lv in ((WAKE, 0.4), (DROP1, 1.0), (DROP1 + 8, 0.5), (GROOVE, 0.6), (DROP2, 1.0), (DROP2 + 8, 0.5),
                  (OUTRO, 0.6)):
        add(dry, hp(crash, 400.0), b * BAR, lv * 0.6)
    # キックと重なる所は低域を削り、ブレイクの頭は低域ごと鳴らす
    for b, lv, cut in ((BREAK1, 0.6, 35.0), (DROP1, 0.35, 140.0), (BREAK2, 0.6, 35.0), (DROP2, 0.4, 140.0),
                       (BARS, 0.4, 35.0)):
        add(dry, fade(hp(slam, cut), 0, 0.5), b * BAR, lv * 0.7)
    for b in (BREAK1, BREAK2, BARS):  # 低い「ドーン」
        n = int(2.2 * SR)
        t = np.arange(n) / SR
        boom = sine(38.0 + 50.0 * np.exp(-t / 0.12), n) * np.exp(-t / 0.55)
        add(dry, stereo(fade(boom, 0.002, 0.3)), b * BAR, 0.45)
    for b, lv in ((STIR, 0.3), (BREAK1, 0.25), (BREAK2, 0.25), (OUTRO + 4, 0.3)):
        add(dry, ting, b * BAR, lv)
    wet = reverb(dry, rt60=3.0, predelay=0.0, bright=0.55, lowcut=300.0, seed=29)
    out = dry + wet * db(-8)
    # リバース: 残響つきのシンバルを逆再生して、場面の頭で終わらせる
    n = 2 * BAR
    src = np.zeros((n, 2))
    add(src, hp(crash, 500.0), 0)
    src = src + reverb(src, rt60=2.5, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.45
    for b in (WAKE, BREAK1, DROP1, GROOVE, BREAK2, DROP2, OUTRO, BARS):
        add(out, rev, b * BAR - n)
    return out


# ================================================================ ミックス

DROP = (DROP1, GROOVE)
BREAK = (BREAK1, BUILD1)
VERSE = (WAKE, BREAK1)

TRACKS = [
    Part("Kick", kick, -11.5, DROP, 14, 4),
    Part("Clap", clap, -32.5, DROP, 15, 4),
    Part("Hats", hats, -28.5, DROP, 17, 4),
    Part("Shaker", shaker, -33.0, (DROP1 + 8, GROOVE), 16, 4),
    Part("Perc", perc, -33.0, DROP, 23, 4),
    Part("Loop", loop, -31.0, DROP, 13, 4),
    Part("Fills", fills, -25.0, (BUILD1 + 4, DROP1), 28, 8),
    Part("Sub", sub, -19.5, DROP, 9, 4),
    Part("Bass", bass, -20.5, DROP, 22, 4),
    Part("Chords", chords, -18.0, DROP, 24, 8),
    Part("Lead", lead, -17.5, DROP, 12, 8),
    Part("Pluck", pluck, -21.5, (GROOVE, BREAK2), 21, 8),
    Part("Piano", piano, -20.0, BREAK, 18, 8),
    Part("Kalimba", kalimba, -21.0, (STIR, WAKE), 25, 8),
    Part("Marimba", marimba, -23.0, VERSE, 10, 4),
    Part("Vibes", vibes, -20.5, VERSE, 20, 8),
    Part("Glock", glock, -22.0, BREAK, 3, 8),
    Part("Harp", harp, -24.0, (BREAK2, BUILD2), 5, 8),
    Part("Pad", pad, -24.0, BREAK, 19, 8),
    Part("Birds", birds, -34.0, (DAWN, STIR), 26, 8),
    Part("Riser", riser, -26.0, (BUILD1, DROP1), 41, 8),
    Part("Impact", impact, -35.0, DROP, 27, 8),
]
