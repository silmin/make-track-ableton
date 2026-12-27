"""「Hazard Heart」: 156 BPM / G マイナーの hyperflip。DJ でつなげる構成。

各パートを曲全体の長さのステム（ステレオ波形）として合成する。
Live 用のクリップへの切り分けは build.py が行う。

展開は、ドラムとベースのイントロ → グルーヴ → フリップ A → ブレイク → ビルド → ドロップ →
ジャングルへの切り替え → フリップ B → ブレイク → ビルド → ドロップ → ドロップの後半 → グルーヴ → アウトロ。
頭と終わりの 16 小節ずつは、ドラムとベースが中心でメロディの薄い、つなぎしろ。

- リズムは 4 つ打ちの強くクリップしたキックと裏拍のオープンハット。その上にジャングルのブレイクビーツを重ねる。
  ベースはキックの裏（8 分の裏）で鳴り、キックと交互に低域を埋める。
  「Jungle Switch」の 8 小節だけ、キックがツーステップになり、ブレイクビーツとリースベースが前に出る。
- 低音は 3 層。8 分の裏のサブ（1 オクターブ上を重ねる）、同じ刻みの中域のベース（基音から鳴らす）、
  その下に敷く持続音（Drone。ルートと 5 度）。持続音はキックの瞬間に深く沈めて、4 つ打ちを残す。
- 厚みは楽器の重なりで出す。短く刻むリード、ピアノ、スタブ、アルペジオ、8 分のスタブ、アシッド、ベルの後ろに、
  ストリングスとスーパーソウの壁を敷く。フリップはピアノとベルのリフ、ドロップはリードが主役。
- 歌は `packs/musicradar-female-vocals` のフレーズを 3〜5 半音上げて G マイナーに合わせ、要所だけに置く
  （フリップ A の頭、ブレイクの頭、ビルドの最後、切り替えの 3 小節目、2 回目のドロップの 9 小節目）。
  伸ばした声を刻んだチョップは、ドロップの 4・12 小節目でリードが休む 2 拍にだけ答える。
- メロディは 16 分 1 つぶんの短い音。小節の頭から入り、フレーズの終わりを空ける。
  ミ♭とラ、半音の動き（レ–ミ♭、ラ–シ♭、ファ♯–ソ）を入れる。
- 警報音と衝突音を演出に使う。ビルドの終わりで Impact 以外の全パートがテープストップで減速し、
  衝突音のあとにドロップへ入る。フレーズの終わりには、同じパートに同じスタッターをかける（STUTTERS、STOPS）。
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
    bitcrush,
    db,
    delay,
    double,
    fade,
    fold,
    hard_clip,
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
    square,
    stereo,
    stutter,
    supersaw,
    svf,
    tape_stop,
    widen,
)

TITLE = "Hazard Heart"
GRID = Grid(156, bars=136)
CLIP = (17.0, -0.3)  # マスターのハードクリップの (持ち上げ量 dB, シーリング dB)
LOOP = (48, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
INTRO, IGROOVE, FLIPA, BREAK1, BUILD1, DROP1, SWITCH = 0, 8, 16, 32, 40, 48, 64
FLIPB, BREAK2, BUILD2, DROP2, DOUT, OGROOVE, OUTRO = 72, 80, 88, 96, 112, 120, 128

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", INTRO, 8),
    ("Intro Groove", IGROOVE, 8),
    ("Flip A", FLIPA, 16),
    ("Breakdown 1", BREAK1, 8),
    ("Build 1", BUILD1, 8),
    ("Drop 1", DROP1, 16),
    ("Jungle Switch", SWITCH, 8),
    ("Flip B", FLIPB, 8),
    ("Breakdown 2", BREAK2, 8),
    ("Build 2", BUILD2, 8),
    ("Drop 2", DROP2, 16),
    ("Drop 2 Out", DOUT, 8),
    ("Outro Groove", OGROOVE, 8),
    ("Outro", OUTRO, 8),
    ("End", BARS, TAIL),
]

FULL = set(bars((DROP1, SWITCH), (DROP2, DOUT)))  # ドロップ
OUTS = set(bars((DOUT, OGROOVE)))  # ドロップの後半。リードが抜けていく
SWITCHES = set(bars((SWITCH, FLIPB)))  # ツーステップに切り替わる場面
FLIPS = set(bars((FLIPA, BREAK1), (FLIPB, BREAK2)))  # ピアノとベルのリフが主役の場面
GROOVES = set(bars((IGROOVE, FLIPA), (OGROOVE, OUTRO)))
THIN = set(bars((INTRO, IGROOVE), (OUTRO, BARS)))  # 頭と終わりの、音の薄い場面
BREAKS = set(bars((BREAK1, BUILD1), (BREAK2, BUILD2)))
BUILDS = set(bars((BUILD1, DROP1), (BUILD2, DROP2)))
BUILD_HEAD = set(bars((BUILD1, BUILD1 + 4), (BUILD2, BUILD2 + 4)))  # ビルドの前半。キックが残る
BUILD_TAIL = BUILDS - BUILD_HEAD  # ビルドの後半。スネアのロールだけになる

# リズム隊が黙る「抜き」: {小節: 黙り始める 16 分位置}。そこから小節の終わりまで空ける。
# 声のチョップ、歌、ベル、フィルはここで鳴る
HOLES = {FLIPA + 15: 8, DROP1 + 3: 12, DROP1 + 11: 14, SWITCH + 3: 12, FLIPB + 7: 8, DROP2 + 3: 12, DROP2 + 11: 14}

# Impact 以外の全パートに同じようにかける切り貼り。ミックス全体を切り貼りしたのと同じ結果になる。
# スタッター: (小節, 16 分位置, 断片の長さ（16 分）, 繰り返す回数)
STUTTERS = [
    (FLIPA + 7, 12, 1.0, 4),
    (DROP1 + 7, 8, 2.0, 2), (DROP1 + 7, 12, 1.0, 4),
    (DROP1 + 15, 8, 1.0, 4), (DROP1 + 15, 12, 0.5, 8),
    (SWITCH + 7, 12, 0.5, 8),
    (DROP2 + 7, 8, 2.0, 2), (DROP2 + 7, 12, 1.0, 4),
    (DROP2 + 15, 8, 1.0, 4), (DROP2 + 15, 12, 0.5, 8),
    (DOUT + 7, 12, 1.0, 4),
]
# テープストップ: (小節, 始まる 16 分位置, 16 分での長さ)。止まったあとは小節の終わりまで無音にする
STOPS = [(BUILD1 + 7, 4, 8), (BUILD2 + 7, 4, 8)]
CRASH_AT = 12  # テープストップのあと、衝突音が鳴る 16 分位置


def hole(bar: int) -> int:
    """その小節でリズム隊が黙り始める 16 分位置。抜きが無ければ 16。"""
    return HOLES.get(bar, 16)


@lru_cache(maxsize=None)
def gap() -> np.ndarray:
    """抜きの間だけ 0 になるゲイン。残響をかける前の音に掛けて、余韻だけを残す。"""
    g = np.ones(N)
    ramp = int(0.004 * SR)
    for b, pos in HOLES.items():
        start = b * BAR + pos * S16
        g[start - ramp : start] = np.linspace(1.0, 0.0, ramp)
        g[start : (b + 1) * BAR] = 0.0
    return g[:, None]


def flip(x: np.ndarray) -> np.ndarray:
    """ステムに、パート共通のスタッターとテープストップをかける。Impact 以外の各パートの最後に通す。"""
    y = x.copy()
    for bar, pos, size, count in STUTTERS:
        a = bar * BAR + int(pos * S16)
        piece = int(size * S16)
        y[a : a + piece * count] = stutter(y[a:], piece, count)
    for bar, pos, length in STOPS:
        a = bar * BAR + pos * S16
        z = a + length * S16
        y[a - BEAT : z] = tape_stop(y[a - BEAT : z], z - a)
        y[z : (bar + 1) * BAR] = 0.0
    return y


def by_bar(value) -> np.ndarray:
    """小節ごとの値 value(小節) を、曲全体のサンプル列にする。小節の境目は 5 ms かけて移る。"""
    v = np.repeat(np.array([value(b) for b in range(BARS + TAIL)], dtype=float), BAR)
    k = int(0.005 * SR)
    return np.convolve(np.pad(v, k, mode="edge"), np.ones(k) / k, mode="same")[k:-k]


# ================================================================ 素材の場所

JUNGLE = "packs/musicradar-jungle/musicradar-90s-jungle-samples"
HITS = "packs/musicradar-dnb-essentials/D_B Essentials/Drum Hits"
DNB_FX = "packs/musicradar-dnb-essentials/D_B Essentials/FX"
DNB170 = "packs/musicradar-dnb-170/musicradar-drumnbass-170bpm"
RAVE = "packs/musicradar-rave-synths/Rave Synths/Multis"
VOX = "packs/musicradar-female-vocals/musicradar-female-vocal-samples"
TRANCE = "packs/musicradar-euphoric-trance/Old School Euphoria/Multisamples"
ALARM = "packs/musicradar-alarm-siren/musicradar-alarm-siren-samples/170bpm"
HORN = "packs/musicradar-future-rave/musicradar-future-rave-samples/Siren-Horn Type Hits"
IMPACT = "packs/musicradar-impact/musicradar-impact-samples"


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


# ================================================================ 和音


class Chord(NamedTuple):
    root: int  # サブベースの音
    pad: tuple[int, ...]  # 和音の中心になる 4 音
    top: int  # スーパーソウで上に重ねる音


CHORDS = {
    "Eb": Chord(27, (63, 67, 70, 74), 79),  # E♭maj7
    "F": Chord(29, (65, 69, 72, 74), 77),  # F6
    "Dm": Chord(26, (62, 65, 69, 72), 77),  # Dm7
    "Gm": Chord(31, (62, 67, 70, 74), 79),
    "D": Chord(26, (62, 66, 69, 72), 78),  # D7。ファ♯がソへ向かう
    "Bb": Chord(34, (62, 65, 70, 72), 77),  # B♭add9
}

MAIN8 = ["Eb", "F", "Dm", "Gm", "Eb", "F", "Gm", "D"]  # IV–V–iii–vi の進行。最後だけ D7 で次の E♭へ
PEDAL8 = ["Gm", "Gm", "Eb", "F", "Gm", "Gm", "Eb", "D"]
BUILD8 = ["Eb", "F", "Gm", "Gm", "Eb", "F", "D", "D"]

# 1 小節に 1 つの和音
PROG = (
    ["Gm"] * 8  # Intro
    + ["Gm", "Gm", "Eb", "F", "Gm", "Gm", "Eb", "D"]  # Intro Groove
    + MAIN8 * 2  # Flip A
    + ["Eb", "F", "Dm", "Gm", "Eb", "F", "Gm", "Gm"]  # Breakdown 1
    + BUILD8  # Build 1
    + MAIN8 * 2  # Drop 1
    + PEDAL8  # Jungle Switch
    + MAIN8  # Flip B
    + ["Eb", "F", "Gm", "Bb", "Eb", "F", "Gm", "Gm"]  # Breakdown 2
    + BUILD8  # Build 2
    + MAIN8 * 2  # Drop 2
    + MAIN8  # Drop 2 Out
    + ["Gm", "Gm", "Eb", "F"] * 2  # Outro Groove
    + ["Gm"] * 8  # Outro
)
assert len(PROG) == BARS


def chord(bar: int) -> Chord:
    """その小節の和音。曲の終わりは Gm で締める。"""
    return CHORDS[PROG[bar]] if bar < BARS else CHORDS["Gm"]


# ================================================================ メロディ
# 1 小節を 16 分のマス 16 個で書く。音名はその位置で鳴り始め、"-" は伸ばし、"." は休み

# ドロップのリード（16 小節）。どの小節も頭から入り、4・12 小節目の後半は声のチョップ、8・16 小節目の後半はベルに譲る
HOOK = seq(
    "bb4 . d5 eb5 | . d5 . bb4 | c5 . d5 . | bb4 . . .",
    "a4 . c5 d5 | . c5 . a4 | f5 . eb5 . | c5 . . .",
    "d5 . f5 g5 | . f5 . d5 | a5 . g5 f5 | . d5 . .",
    "g5 . . d5 | . bb4 . . | . . . . | . . . .",
    "bb4 . d5 eb5 | . d5 . bb4 | c5 . d5 . | g5 . . .",
    "a5 . g5 f5 | . c5 . a4 | f5 . eb5 . | c5 . d5 .",
    "bb4 . d5 g5 | . f5 . d5 | bb5 . a5 g5 | . d5 . .",
    "f#5 . . d5 | . a4 . . | . . . . | . . . .",
    "bb4 . d5 eb5 | . d5 . bb4 | c5 . d5 . | bb4 . d5 .",
    "f5 . . c5 | . a4 . c5 | f5 . g5 . | a5 . . .",
    "a5 . g5 f5 | . d5 . f5 | a5 . . c6 | . a5 . .",
    "bb5 . . g5 | . d5 . . | . . . . | . . . .",
    "bb4 . d5 eb5 | . d5 . bb4 | c5 . d5 . | g5 . . .",
    "a5 . g5 f5 | . c5 . a4 | f5 . eb5 . | c5 . d5 .",
    "g5 . a5 bb5 | . a5 . g5 | d6 . c6 bb5 | . a5 . g5",
    "a5 . . f#5 | . d5 . . | . . . . | . . . .",
)

# フリップのベルのリフ（8 小節）。歌が入る 1 小節目は空け、5 小節目でフックの頭を予告する
RIFF_FLIP = seq(
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | c5 . c5 . | f5 . eb5 .",
    "d5 . . d5 | . f5 . a5 | . g5 f5 . | d5 . . .",
    "g5 . . d5 | . bb4 . d5 | g5 . . . | . . . .",
    "bb4 . d5 eb5 | . d5 . . | . . . . | . . . .",
    ". . . . | . . . . | c5 . c5 . | f5 . eb5 .",
    "d5 . . g5 | . bb5 . a5 | . g5 d5 . | bb4 . . .",
    "a4 . . d5 | . f#5 . . | . . . . | . . . .",
)

# ドロップの 4・12 小節目で、リードが休む 2 拍に答える声のチョップ
ANSWER = seq(". . . . | . . . . | d5 . g5 . | f5 d5 . bb4")

# フレーズの終わり（ドロップの 8・16 小節目、フリップ B の最後）に入るベル
RIFF_TURN = seq(". . . . | . . . . | d5 . a5 . | f#5 . d5 .")

# ジャングルへ切り替わる 8 小節のベル。3 小節目は歌に譲る
RIFF_SWITCH = seq(
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . d5 . | f5 . d5 . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | c5 . a4 . | f5 . d5 .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . d5 . | g5 . bb5 . | a5 . g5 .",
    ". . . . | . . . . | . . . . | . . . .",
    "d5 . . d5 | . . f#5 . | a5 . . . | . . . .",
)

# イントロの後半とアウトロの頭で鳴らす、ベルの予告（4 小節）
RIFF_HINT = seq(
    ". . . . | . . . . | d5 . . . | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
    ". . . . | . . . . | g5 . . d5 | . . . .",
    ". . . . | . . . . | . . . . | . . . .",
)

# ブレイクの後半 4 小節のベル。フックの形を、間を空けて先に聴かせる
RIFF_BREAK = seq(
    "bb4 . . . | d5 . eb5 . | . . d5 . | bb4 . . .",
    "a4 . . . | c5 . d5 . | . . c5 . | a4 . . .",
    "d5 . . . | f5 . g5 . | . . f5 . | d5 . . .",
    "g5 . . . | d5 . . . | bb4 . . . | . . . .",
)

# ビルドの後半 4 小節のスタブ。同じ音を刻み、1 小節ごとに上げる。最後の小節はテープストップで止まる
RIFF_BUILD = seq(
    "d5 . . . | d5 . . . | d5 . . . | d5 . . .",
    "f5 . f5 . | f5 . f5 . | f5 . f5 . | f5 . f5 .",
    "g5 . g5 . | g5 . g5 . | g5 g5 g5 g5 | g5 g5 g5 g5",
    "a5 a5 a5 a5 | a5 a5 a5 a5 | . . . . | . . . .",
)

# アシッドの 16 分の形（2 小節でひと回り）。"r" は和音のルート、"R" は 1 オクターブ上でフィルターを開く
ACID = [
    "r r R r | . r r R | r r . r | R r r .",
    "r . r r | R r . r | r R r r | . r R r",
]

ARP16 = [0, 2, 1, 2, 3, 2, 1, 2, 0, 2, 1, 2, 3, 2, 1, 3]  # 和音の 4 音を 16 分でなぞる順
# 中低域のスタブの 1 小節: (16 分位置, 和音の何番目の音か, 強さ)。拍ごとに「タン・タタ」と刻み、裏拍を強く弾く
STAC = [(pos, i, v) for beat, (a, b) in enumerate([(0, 2), (1, 2), (3, 2), (1, 2)])
        for pos, i, v in ((4 * beat, a, 0.7), (4 * beat + 2, b, 1.0), (4 * beat + 3, a, 0.6))]
STAB = [0, 3, 6, 9, 12, 14]  # 和音を刻む 16 分位置（レイヴピアノの刻み）


# ================================================================ リズムの骨組み


def kick_steps(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。"""
    if bar in SWITCHES:
        steps = [0, 6, 10] if bar % 4 == 3 else [0, 10]  # ツーステップ
    elif bar in BREAKS or bar in BUILD_TAIL:
        steps = []
    else:
        steps = [0, 4, 8, 12]
    return [s for s in steps if s < hole(bar)]


# (小節, 16 分位置)。最後の和音の頭でも 1 発鳴らす
KICKS = [(b, s) for b in range(BARS) for s in kick_steps(b)] + [(BARS, 0)]
KICK_BEATS = [b * 4 + s / 4 for b, s in KICKS]


def sidechain(depth: float, release: float = 0.5) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


def snare_steps(bar: int) -> list[tuple[int, float, bool]]:
    """その小節のスネア: (16 分位置, 強さ, ゴーストノートか)。2・4 拍のほかに、裏で軽く鳴らす。"""
    if bar in FULL or bar in OUTS:
        ghosts = [(7, 0.3), (10, 0.25)] if bar % 2 == 0 else [(7, 0.3), (9, 0.22), (15, 0.22)]
        level = 1.0
    elif bar in SWITCHES:
        ghosts = [(7, 0.28), (9, 0.22)] if bar % 2 == 0 else [(7, 0.28), (14, 0.28)]
        level = 1.0
    elif bar in FLIPS:
        ghosts = [(10, 0.22)] if bar % 2 == 1 else []
        level = 0.9
    elif bar in GROOVES or bar in BUILD_HEAD:
        ghosts, level = [], 0.85
    elif INTRO + 4 <= bar < IGROOVE or OUTRO <= bar < OUTRO + 4:
        ghosts, level = [], 0.7
    else:
        return []
    steps = [(4, level, False), (12, level, False)] + [(pos, vel, True) for pos, vel in ghosts]
    return [s for s in steps if s[0] < hole(bar)]


# 2・4 拍のスネアが鳴る拍
SNARE_BEATS = [b * 4 + pos / 4 for b in range(BARS) for pos, _, ghost in snare_steps(b) if not ghost]


@lru_cache(maxsize=None)
def backbeat() -> np.ndarray:
    """スネアの瞬間だけ和音やメロディを沈めるゲイン。スネアを大きくせずに、2・4 拍を聞こえやすくする。"""
    return pump(N, BEAT, SNARE_BEATS, 0.4, 0.3)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    """サイン波の胴鳴りを強くクリップして矩形波に近づけた、硬いキック。8 分 1 つぶんで鳴り終わる。

    クリップで 150〜400 Hz に奇数次の倍音が立つ。頭のアタックはパックのキックの高域を重ねる。
    """
    n = int(0.185 * SR)
    t = np.arange(n) / SR
    freq = 49.0 + 150.0 * np.exp(-t / 0.028) + 700.0 * np.exp(-t / 0.004)
    body = hard_clip(sine(freq, n) * np.exp(-t / 0.09) * 3.5, 1.0)
    body = bell(lp(body, 3000.0), 320.0, -3.0, 1.0)
    top = hp(mono(load(f"{HITS}/Jump Up Kick 02.wav")), 1200.0)
    hit = body.copy()
    add(hit, top, 0, 0.3)  # アタックの高域は控えめにして、2・4 拍のスネアと裏拍のハットに譲る
    hit = shelf(hp(hit, 30.0), 80.0, -3.0, "low")  # 基準に合わせて sub を引く
    hit = fade(hard_clip(hit, 0.9 * np.abs(hit).max()), 0.0003, 0.02)  # フィルターで伸びたピークをそろえ直す
    out = np.zeros(N)
    for b, s in KICKS:
        # ドロップを際立たせるため、それ以外の場面では少し抑える
        level = db(-2.0) if b in THIN else 1.0 if b in FULL | SWITCHES or b >= BARS else db(-1.0)
        add(out, hit, b * BAR + s * S16, level)
    return flip(stereo(out))


def snare() -> np.ndarray:
    """2・4 拍のスネア。パックのスネア 3 つとクラップを重ねて、強くクリップする。

    短く切って余韻も小さくする。同じ音量（Part.loudness）でも、1 発が大きくなる。
    """
    n = int(0.14 * SR)
    full = np.zeros((n, 2))
    add(full, load(f"{HITS}/Jump Up Snare 01.wav"), 0)
    add(full, load(f"{HITS}/D_B Snare 15.wav"), 0, 0.6)
    add(full, load(f"{HITS}/D_B Snare 11.wav"), 0, 0.6)  # 高域のざらついた層
    add(full, load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.2 * SR)], 0, 0.5)
    full = fade(hard_clip(full * 2.2 / np.abs(full).max(), 1.0), 0, 0.04)
    ghost = fade(load(f"{HITS}/D_B Snare 13.wav")[: int(0.12 * SR)], 0, 0.04)
    out = np.zeros((N, 2))
    for b in range(BARS):
        for pos, vel, is_ghost in snare_steps(b):
            add(out, ghost if is_ghost else full, b * BAR + pos * S16, vel)
    wet = reverb(out, rt60=0.5, predelay=0.008, bright=0.7, lowcut=500.0, seed=11)
    return flip(widen(hp(out + wet * db(-18), 150.0), 1.4))


def hats() -> np.ndarray:
    """裏拍のオープンハットと、その間を埋める 16 分のクローズハット。8 分ごとに左右へ振る。"""
    rng = np.random.default_rng(2)
    opened = mono(fade(load(f"{HITS}/D_B Hat 12.wav")[: int(0.17 * SR)], 0, 0.05))
    closed = mono(fade(load(f"{HITS}/D_B Hat 02.wav")[: int(0.07 * SR)], 0, 0.03))
    off = np.zeros((2 * BAR, 2))  # 裏拍のオープン
    fill = np.zeros((2 * BAR, 2))  # 16 分のクローズ。裏拍（オープンの位置）は空ける
    eight = np.zeros((2 * BAR, 2))  # 8 分のクローズ
    for i in range(32):
        side = 0.7 if (i // 2) % 2 else -0.7  # 8 分ごとに左右を入れ替える
        if i % 4 == 2:
            add(off, pan(opened, side * 0.8), i * S16, rng.uniform(0.92, 1.05))
        else:  # 拍の頭は弱くして、裏拍のオープンを際立たせる
            add(fill, pan(closed, -side), i * S16 + int(rng.uniform(0, 0.002) * SR),
                [0.15, 0.25, 0.0, 0.3][i % 4] * rng.uniform(0.85, 1.1))
        if i % 2 == 0:
            add(eight, pan(closed, side), i * S16, [0.55, 0.35][(i // 2) % 2] * rng.uniform(0.85, 1.1))
    four = FULL | OUTS | FLIPS | GROOVES | THIN | BUILD_HEAD
    out = place(split(off), sorted(four))
    out += place(split(fill), sorted(FULL | OUTS | FLIPS | GROOVES | BUILDS | set(bars((INTRO + 4, IGROOVE)))))
    out += place(split(eight), sorted(SWITCHES)) + place(split(off), sorted(SWITCHES)) * 0.5
    level = by_bar(lambda b: 0.75 if b in THIN else 0.85 if b in FLIPS | GROOVES | BUILDS else 1.0)
    out = shelf(hp(out * gap() * level[:, None], 500.0), 8000.0, 3.0)
    return flip(shelf(out, 3500.0, 4.0))  # 基準に合わせて high から上を足す


@lru_cache(maxsize=None)
def break_loop(name: str) -> np.ndarray:
    """158 BPM のブレイクビーツ（2 小節）を、曲のテンポの格子に並べ直す。"""
    x = load(f"{JUNGLE}/158bpm/{name}", trim_db=None)
    n = int(round(2 * 4 * 60.0 / 158.0 * SR))
    x = np.concatenate([x, np.zeros((max(0, n - len(x)), 2))])[:n]
    return reslice(x, 2, BAR)


def breaks() -> np.ndarray:
    """ジャングルのブレイクビーツ。4 つ打ちの場面では低域を切って上に重ね、切り替えの場面では前に出す。"""
    a1, a2 = split(break_loop("Jungle_BeatA_158_01.wav")), split(break_loop("Jungle_BeatA_158_02.wav"))
    c1, c2 = split(break_loop("Jungle_BeatC_158_01.wav")), split(break_loop("Jungle_BeatC_158_02.wav"))
    b1, b2 = split(break_loop("Jungle_BeatB_158_01.wav")), split(break_loop("Jungle_BeatB_158_02.wav"))

    def turn(section: set[int], last: bool) -> list[int]:
        """8 小節の最後の 2 小節（last）か、それ以外の小節を取り出す。"""
        return sorted(b for b in section if (b % 8 >= 6) == last)

    light = GROOVES | FLIPS | BUILD_HEAD
    heavy = FULL | OUTS
    top = place(a1, turn(light, False)) + place(a2, turn(light, True))
    top = hp(top, 320.0) * 0.8
    top += hp(place(c1, turn(heavy, False)) + place(c2, turn(heavy, True)), 250.0)
    front = hp(place(b1, turn(SWITCHES, False)) + place(b2, turn(SWITCHES, True)), 110.0)

    def crunch(x: np.ndarray) -> np.ndarray:
        x = saturate(bitcrush(x * gap(), 9.0, 3), 2.0)  # 古いサンプラーのざらつき
        x = widen(shelf(x, 6000.0, 2.0), 1.7)
        x = shelf(x, 3500.0, 4.0)  # 基準に合わせて high から上を足す
        return hard_clip(x, 0.45 * np.abs(x).max()) / np.abs(x).max()  # 打点の突出をならす

    return flip(crunch(top) + crunch(front) * 2.0)


def perc() -> np.ndarray:
    """16 分のタンバリン、4 分のライド、裏で鳴る音程のあるパーカッション。"""
    rng = np.random.default_rng(3)
    tamb = mono(load(f"{HITS}/D_B Tamb 02.wav"))
    ride = pan(mono(fade(load(f"{HITS}/D_B Cymbal 05.wav")[: int(0.3 * SR)], 0, 0.12)), -0.6)
    tock = pan(mono(load(f"{HITS}/D_B Perc 12.wav")), -0.8)
    tick = pan(mono(load(f"{HITS}/D_B Perc 10.wav")), 0.8)
    shake = np.zeros((2 * BAR, 2))
    for i in range(32):
        add(shake, pan(tamb, 0.8 if i % 2 else -0.8), i * S16 + int(rng.uniform(0, 0.002) * SR),
            [0.85, 0.35, 0.6, 0.4][i % 4] * rng.uniform(0.85, 1.1))
    out = place(split(shake), sorted(FULL | OUTS)) * 0.6
    # 2 小節でひと回りするパーカッション: (16 分位置, 音, 強さ)
    figure = [
        [(3, tock, 0.5), (6, tick, 0.4), (11, tock, 0.45), (14, tick, 0.5)],
        [(3, tock, 0.5), (9, tick, 0.4), (14, tock, 0.45), (15, tick, 0.4)],
    ]
    for b in range(BARS):
        if b in GROOVES or b in FLIPS or INTRO + 4 <= b < IGROOVE or OUTRO <= b < OUTRO + 4:
            for pos, hit, vel in figure[b % 2]:
                add(out, hit, b * BAR + pos * S16, vel)
        if DROP2 <= b < OGROOVE:  # 2 回目のドロップでは 4 分のライドを足す
            for pos in (0, 4, 8, 12):
                add(out, ride, b * BAR + pos * S16, 0.5)
    out = shelf(hp(out * gap(), 400.0), 9000.0, 2.0)
    out = shelf(out, 3500.0, 4.0)  # 基準に合わせて high から上を足す
    return flip(hard_clip(out, 0.5 * np.abs(out).max()))


def fills() -> np.ndarray:
    """ビルドのスネアロールと、フレーズ終わりのフィル。抜きの拍を埋める。"""
    hit = fade(load(f"{HITS}/Jump Up Snare 03.wav")[: int(0.2 * SR)], 0, 0.08)
    clap = fade(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.16 * SR)], 0, 0.06)
    roll_hit = load(f"{HITS}/Pitched Roll 06.wav")
    out = np.zeros((N, 2))

    def roll(start_bar: int) -> None:
        # 8 分 → 16 分 → 32 分と細かくしながら音量とピッチを上げる。最後の小節はテープストップで止まる
        for bar, div in enumerate((8, 16, 16, 32)):
            for i in range(div):
                pos = bar * 16 + i * 16 / div
                prog = pos / 64.0
                vel = (0.35 + 0.65 * prog**1.5) * (1.0 if i % 2 == 0 else 0.8)
                start = start_bar * BAR + int(pos * S16)
                add(out, repitch(hit, 5.0 * prog**2), start, vel)
                if prog > 0.5 and i % 2 == 0:
                    add(out, clap, start, vel * 0.5)

    def snare_fill(bar: int, positions: list[int]) -> None:
        for k, pos in enumerate(positions):
            add(out, hit, bar * BAR + pos * S16, 0.5 + 0.45 * k / max(1, len(positions) - 1))

    roll(BUILD1 + 4)
    roll(BUILD2 + 4)
    snare_fill(IGROOVE - 1, [12, 14, 15])
    snare_fill(FLIPA - 1, [8, 10])
    snare_fill(FLIPA + 15, [8, 10])
    snare_fill(DROP1 + 3, [12, 13, 15])
    snare_fill(DROP1 + 11, [14, 15])
    snare_fill(SWITCH + 3, [12, 13, 14, 15])
    snare_fill(FLIPB + 7, [8, 10, 12, 13, 14, 15])
    snare_fill(DROP2 + 3, [12, 13, 15])
    snare_fill(DROP2 + 11, [14, 15])
    snare_fill(OGROOVE - 1, [8, 10])
    snare_fill(OUTRO - 1, [12, 14, 15])
    snare_fill(BARS - 1, [8, 10, 12, 14])
    for b in (SWITCH - 1, FLIPB - 1):  # 切り替えの前後には、ピッチの付いたロールを入れる
        add(out, roll_hit, b * BAR + 8 * S16, 0.7)
    wet = reverb(out, rt60=0.8, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return flip(hp(out + wet * db(-13), 160.0))


# ================================================================ ベース
# "r" はルート（サブと中域の両方）、"R" はサブだけ、"o" は中域だけが 1 オクターブ上ではじく音。
# 音名を書いたマスはその音（サブの高さで書く）。キックが拍の頭で鳴るので、ベースは 8 分の裏で鳴らす

OFF = ". . r - | . . r - | . . r - | . . r -"
OFF_PICK = ". . r - | . . r - | . . r - | . . r r"
OFF_RUN = ". . r - | . . r r | . . r - | . r r r"
OFF_POP = ". . r - | . . r o | . . r - | . . r o"
DROP_BASS = [OFF, OFF_PICK, OFF, OFF_RUN, OFF, OFF_POP, OFF, OFF_PICK]
FLIP_BASS = [OFF, OFF, OFF, OFF_PICK]
BREAK_BASS = "R - - - | - - - - | - - - - | - - - ."
# ツーステップの場面（8 小節）。キックの位置（頭と 3 拍目の裏）で長く鳴らし、小節の終わりで動く
SWITCH_BASS = [
    "r - - - | - - . . | . . r - | - - . .",
    "r - - - | - - . r | - - r - | bb1 - c2 -",
    "r - - - | - - . . | . . r - | - - . .",
    "r - - - | - - . r | - - r - | . . . .",
    "r - - - | - - . . | . . r - | - - . .",
    "r - - - | - - . r | - - r - | d2 - bb1 -",
    "r - - - | - - . . | . . r - | - - . .",
    "r - - - | - - r - | r - r - | r r r r",
]


def bass_bar(bar: int) -> list[tuple[int, int, int, float, str]]:
    """その小節のベース: (16 分位置, 16 分での長さ, サブの MIDI ノート, 強さ, 記号)。"""
    if bar in FULL or bar in OUTS:
        text, level = DROP_BASS[bar % 8], 1.0
    elif bar in SWITCHES:
        text, level = SWITCH_BASS[bar - SWITCH], 1.0
    elif bar in FLIPS or bar in GROOVES or bar in BUILD_HEAD:
        text, level = FLIP_BASS[bar % 4], 0.9
    elif bar in BREAKS and bar % 8 >= 4:
        text, level = BREAK_BASS, 0.5
    elif bar in THIN:  # 頭と終わりは、キックとサブだけで同じ刻みを続ける
        text, level = OFF, 0.8
    else:
        return []
    out = []
    for pos, length, c in runs(text):
        if pos >= hole(bar):
            continue
        m = chord(bar).root if c in "rRo" else note(c)
        out.append((pos, min(length, hole(bar) - pos), m, level * (0.85 if c == "o" else 1.0), c))
    return out


@lru_cache(maxsize=None)
def sub_note(m: int, gate_n: int) -> np.ndarray:
    """サイン波のサブベース 1 音。1 オクターブ上を重ねて、60 Hz より上にも胴を持たせる。位相は音の頭で 0 から始める。"""
    n = gate_n + int(0.012 * SR)
    f = midi_hz(m)
    return (sine(f, n) + 0.6 * sine(2.0 * f, n)) * adsr(n, gate_n, 0.004, 0.3, 0.9, 0.008)


def sub() -> np.ndarray:
    """キックの裏で鳴るサブベース。基音と 1 オクターブ上の 2 層。歪ませて、小さなスピーカーでも聞こえる倍音を足す。"""
    x = np.zeros(N)
    for bar in range(BARS):
        for pos, length, m, vel, c in bass_bar(bar):
            if c != "o":
                add(x, sub_note(m, int((length - 0.1) * S16)), bar * BAR + pos * S16, vel)
    n = 2 * BAR  # 最後の和音は伸ばして消える
    add(x, (sine(midi_hz(31), n) + 0.6 * sine(midi_hz(43), n)) * np.exp(-np.arange(n) / SR / 0.7), BARS * BAR)
    x = saturate(x * 1.4, 3.0)
    x = hp(lp(x, 220.0), 25.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.92, release=0.5, curve=2.0)
    return flip(stereo(x) * gap())


@lru_cache(maxsize=None)
def buzz_note(m: int, gate_n: int) -> np.ndarray:
    """パックのブザーのようなシンセベース 1 音。左右でわずかに速さを変えて、倍音を広げる。"""
    n = gate_n + int(0.03 * SR)
    src = mono(sampled(f"{RAVE}/Buzz", m))
    x = np.stack([repitch(src, 0.07)[:n], repitch(src, -0.07)[:n]], axis=1)
    return x * adsr(len(x), gate_n, 0.002, 0.2, 0.7, 0.025)[:, None]


def bass() -> np.ndarray:
    """サブの 1 オクターブ上で同じ刻みを弾く中域のベース。基音から鳴らして胴を作る。

    強くクリップし、上の帯域は折り返して角を立てる。
    """
    x = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in BREAKS or bar in THIN or bar in SWITCHES:
            continue
        for pos, length, m, vel, c in bass_bar(bar):
            if c != "R":
                add(x, buzz_note(m + (24 if c == "o" else 12), int((length - 0.2) * S16)), bar * BAR + pos * S16, vel)
    x = hard_clip(x * 3.0 / np.abs(x).max(), 1.0)
    # グルーヴとフリップではこもらせ、ドロップで開く
    cutoff = by_bar(lambda b: 9000.0 if b in FULL else 4000.0 if b in OUTS else 1800.0 if b in FLIPS else 1100.0)
    x = hp(svf(x, cutoff, q=0.8), 70.0)  # 基音（73〜98 Hz）を残す
    low = lp(x, 220.0)
    x = x - low + stereo(mono(low))  # 低域は中央に寄せる
    x = hard_clip(x, 0.7 * np.abs(x).max())
    edge = hp(x, 600.0)
    x = x + hp(fold(edge * 3.0 / np.abs(edge).max(), 1.0), 1500.0) * (0.35 * np.abs(x).max())  # 金属的な倍音
    x *= pump(N, BEAT, KICK_BEATS, 0.8, release=0.5, curve=2.0)[:, None]
    return flip(x * gap())


@lru_cache(maxsize=None)
def drone_bar(m: int) -> np.ndarray:
    """低い持続音 1 小節ぶん。ルートと 5 度のノコギリ波を、左右でわずかにずらして重ねる。

    位相は小節の頭でそろえるので、同じ和音の小節は同じ波形になる。
    """
    n = BAR + int(0.05 * SR)
    f = midi_hz(m)
    left = saw(f * 1.003, n) + saw(f * 1.497, n, 0.3) * 0.5
    right = saw(f * 0.997, n, 0.5) + saw(f * 1.503, n, 0.8) * 0.5
    x = np.stack([left, right], axis=1) + stereo(sine(f, n)) * 0.8
    return x * adsr(n, BAR - int(0.01 * SR), 0.02, 1.0, 1.0, 0.04)[:, None]


def drone() -> np.ndarray:
    """ベースの下に敷く低い持続音（ルートと 5 度）。低音の厚みと広がりを足す。

    キックが鳴っている 8 分の間は深く沈めるので、4 つ打ちの場面では 8 分の裏でベースと一緒に鳴る。
    キックの無いブレイクでは、切れ目なく伸びる。
    """
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in THIN or bar in SWITCHES or bar in BUILD_TAIL:
            continue
        add(out, drone_bar(chord(bar).root + 12), bar * BAR)
    cutoff = by_bar(lambda b: 420.0 if b in FULL else 360.0 if b in OUTS | BREAKS else 300.0)
    level = by_bar(lambda b: 1.0 if b in FULL else 0.9 if b in OUTS else 0.5 if b in BREAKS
                   else 0.7 if b in FLIPS else 0.55)
    out = svf(out, cutoff, q=0.7, poles=4) * level[:, None]
    out = saturate(out * 1.2 / np.abs(out).max(), 1.5)
    out = hp(out, 60.0)
    low = lp(out, 150.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    out = out * gap() * pump(N, BEAT, KICK_BEATS, 0.95, release=0.55, curve=5.0)[:, None]
    return flip(out)


@lru_cache(maxsize=None)
def reese_note(m: int, gate_n: int) -> np.ndarray:
    """パックの歪んだドラムンベースのベース 1 音。左右でわずかに速さを変えて広げる。"""
    n = gate_n + int(0.03 * SR)
    src = mono(sampled(f"{DNB170}/Bass/Bass A Multis", m, match="dist"))
    x = np.stack([repitch(src, 0.06)[:n], repitch(src, -0.06)[:n]], axis=1)
    return x * adsr(n, gate_n, 0.004, 0.3, 0.85, 0.02)[:, None]


def reese() -> np.ndarray:
    """ツーステップの場面で前に出る、うなるベース。低い所はサブに任せる。"""
    out = np.zeros((N, 2))
    for bar in sorted(SWITCHES):
        for pos, length, m, vel, c in bass_bar(bar):
            add(out, reese_note(m + 12, int((length - 0.15) * S16)), bar * BAR + pos * S16, vel)
    out = hp(out, 90.0)
    low = lp(out, 250.0)
    out = out - low + stereo(mono(low))  # 低域は中央に寄せる
    out = hard_clip(out, 0.6 * np.abs(out).max()) * gap()
    return flip(out * sidechain(0.5, 0.4))


# ================================================================ 和音の楽器


@lru_cache(maxsize=None)
def stab(notes: tuple[int, ...], gate_n: int) -> np.ndarray:
    """スーパーソウの和音 1 発。左右それぞれに別のデチューンの層を置いて広げる。"""
    rng = np.random.default_rng(5000 + 7 * sum(notes) + gate_n % 97)
    n = gate_n + int(0.08 * SR)
    out = np.zeros((n, 2))
    for i, m in enumerate(notes):
        f = midi_hz(m)
        x = supersaw(f, n, rng, 24.0, 1.0) * 0.45
        x[:, 0] += supersaw(f, n, rng, 27.0, 0.0)[:, 0] * 0.9
        x[:, 1] += supersaw(f, n, rng, 21.0, 0.0)[:, 1] * 0.9
        out += x * (1.0 if i < 4 else 0.7)
    return out * adsr(n, gate_n, 0.004, 0.25, 0.8, 0.03)[:, None]


def chords() -> np.ndarray:
    """スーパーソウの和音。ドロップでは短く刻み、下に伸ばした層を敷いて壁にする。"""
    short = np.zeros((N, 2))
    wall = np.zeros((N, 2))
    for bar in range(BARS):
        c = chord(bar)
        notes = c.pad + (c.top, c.pad[3] + 12, c.top + 12)  # 上の 2 音は 1 オクターブ上にも重ねる
        if bar in FULL or bar in OUTS:
            for pos in STAB:
                if pos < hole(bar):
                    add(short, stab(notes, S16), bar * BAR + pos * S16)
            if bar in FULL:  # 下に伸ばした層。後半の 8 小節は大きくする
                add(wall, stab(notes, hole(bar) * S16 - int(0.02 * SR)), bar * BAR, 0.6 if bar % 16 >= 8 else 0.4)
        elif bar in BUILDS:  # 8 分で刻み、フィルターを開いていく
            for pos in range(0, 16, 2):
                add(short, stab(notes, int(1.2 * S16)), bar * BAR + pos * S16, 0.8)
    c = chord(BARS)
    add(wall, stab(c.pad + (c.top,), 2 * BAR), BARS * BAR, 0.6)
    cutoff = automate([(0, 600), (BUILD1, 600), (BUILD1 + 7.25, 6000), (DROP1, 14000), (BUILD2 - 0.01, 14000),
                       (BUILD2, 600), (BUILD2 + 7.25, 7000), (DROP2, 15000), (DOUT, 15000), (OGROOVE, 2500),
                       (BARS, 2500), (BARS + 0.01, 9000), (BARS + TAIL, 3000)], log=True)
    level = automate([(0, 1.0), (BUILD1, 0.3), (BUILD1 + 7.25, 0.9), (DROP1, 1.0), (BUILD2 - 0.01, 1.0),
                      (BUILD2, 0.3), (BUILD2 + 7.25, 0.9), (DROP2, 1.0), (DOUT, 1.0), (OGROOVE, 0.5),
                      (BARS + TAIL, 0.5)])
    out = (short * sidechain(0.5, 0.45) + wall * sidechain(0.9, 0.7)) * backbeat()
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    out = hp(out, 220.0) * gap()
    out = hard_clip(out, 0.3 * np.abs(out).max())  # 角を立てて高域を足す
    wet = reverb(out, rt60=1.0, predelay=0.015, bright=0.55, lowcut=400.0, seed=21)
    out = shelf(out + wet * db(-16), 3500.0, 3.0)  # 基準に合わせて high から上を足す
    return flip(hard_clip(out, 0.7 * np.abs(out).max()))


@lru_cache(maxsize=None)
def piano_note(m: int, gate_n: int) -> np.ndarray:
    """パックのレイヴピアノ 1 音。サンプルは 18 セントほど高いので、そのぶん下げる。"""
    x = repitch(sampled(f"{RAVE}/RavePiano", m, c4=72), -0.18)[: gate_n + int(0.04 * SR)]
    return fade(x, 0.0, 0.04)


def piano() -> np.ndarray:
    """レイヴピアノの和音の刻み。フリップで前に出て、ブレイクでは数を減らす。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in FLIPS:
            steps, level = STAB, 1.0
        elif bar in BREAKS:
            steps, level = [0, 6, 12], 0.8
        elif IGROOVE + 4 <= bar < FLIPA or OGROOVE <= bar < OGROOVE + 4:
            steps, level = [0, 6, 12], 0.6
        elif bar in OUTS:
            steps, level = STAB, 0.6
        else:
            continue
        c = chord(bar)
        for pos in steps:
            if pos >= hole(bar):
                continue
            for i, m in enumerate((c.pad[0] - 12,) + c.pad):  # 低い音は中央、上の 4 音は左右に並べる
                hit = pan(mono(piano_note(m, int(1.1 * S16))), (0.0, -0.7, 0.4, -0.4, 0.7)[i])
                add(out, hit, bar * BAR + pos * S16 + i * int(0.004 * SR), level * (1.0 if pos in (0, 6, 12) else 0.8))
    out = saturate(hp(out, 180.0) * gap() * 1.5 / np.abs(out).max(), 1.5)
    out = out * sidechain(0.35, 0.4) * backbeat()
    wet = reverb(out, rt60=0.9, predelay=0.012, bright=0.5, lowcut=400.0, seed=24)
    out = shelf(out + wet * db(-14), 5000.0, 2.0)
    return flip(shelf(out, 3500.0, 3.0))  # 基準に合わせて high から上を足す


@lru_cache(maxsize=None)
def lead_note(m: int, gate_n: int) -> np.ndarray:
    """パックのレイヴリード（5 度が重なった音）に、ノコギリ波を重ねたリード 1 音。

    サンプルは 17 セントほど高いので、そのぶん下げる。下の層（1〜2 オクターブ下）は lead() で切る。
    """
    n = gate_n + int(0.03 * SR)
    x = repitch(sampled(f"{RAVE}/Rave_Lead", m, c4=72), -0.17)[:n] * 0.7
    f = midi_hz(m)
    synth = np.stack([saw(f * 1.004, n) + square(f, n, 0.2) * 0.5, saw(f * 0.996, n, 0.5) + square(f, n, 0.7) * 0.5],
                     axis=1)
    x = x + svf(synth, 11000.0, q=0.8)[: len(x)] * 0.35
    return x * adsr(len(x), gate_n, 0.003, 0.15, 0.8, 0.02)[:, None]


def lay(out: np.ndarray, notes: list[tuple[int, int, int, int]], start_bar: int, shift: int = 0,
        gain: float = 1.0, gate: float = 0.85) -> None:
    """リードのメロディを start_bar から out に置く。"""
    for b, pos, length, m in notes:
        add(out, lead_note(m + shift, int(length * S16 * gate)), (start_bar + b) * BAR + pos * S16, gain)


def lead() -> np.ndarray:
    """ドロップのリード。1 オクターブ下を重ねて胴を足す。2 回目のドロップは 1 オクターブ上も重ね、

    ドロップの後半は前半の 4 小節だけ鳴らす。
    """
    out = np.zeros((N, 2))
    lay(out, HOOK, DROP1)
    lay(out, HOOK, DROP1, shift=-12, gain=0.3)
    lay(out, HOOK, DROP2)
    lay(out, HOOK, DROP2, shift=-12, gain=0.3)
    lay(out, HOOK, DROP2, shift=12, gain=0.4)
    lay(out, [n for n in HOOK if n[0] < 4], DOUT, gain=0.8)
    out = hp(out, 300.0)
    out = hard_clip(out, 0.35 * np.abs(out).max())
    out = out * sidechain(0.3, 0.4) * backbeat()
    out = out + delay(out, 3 * S16 / SR, 0.3, 5000.0, repeats=3) * db(-15)
    wet = reverb(out, rt60=0.7, predelay=0.015, bright=0.55, lowcut=500.0, seed=22)
    out = shelf(out + wet * db(-16), 7000.0, 2.0)
    out = shelf(out, 3500.0, 3.0)  # 基準に合わせて high から上を足す
    return flip(hard_clip(out, 0.6 * np.abs(out).max()))


@lru_cache(maxsize=None)
def pluck_note(m: int, vel: float) -> np.ndarray:
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = saw(f, n) + saw(f * 1.006, n, 0.37) + square(f / 2.0, n, 0.2) * 0.5
    x = svf(x, 400.0 + 6500.0 * vel * np.exp(-t / 0.045), q=1.6, poles=4)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.07) * vel


def arp() -> np.ndarray:
    """和音を 16 分でなぞる短いプラック。1 音ごとに左右へ振る。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in FULL or bar in OUTS:
            level = 1.0
        elif bar in FLIPS and bar % 16 >= 8:  # フリップ A の後半とフリップ B
            level = 0.7
        elif bar in BUILD_TAIL:  # ビルドの後半は 1 小節ごとに大きくする
            level = 0.4 + 0.15 * (bar % 4)
        else:
            continue
        notes = chord(bar).pad
        for pos in range(hole(bar)):
            vel = 1.0 if pos in STAB else 0.6
            add(out, pan(pluck_note(notes[ARP16[pos]] + 12, vel), 0.6 if pos % 2 else -0.6),
                bar * BAR + pos * S16, level)
    out = hp(out, 300.0) * sidechain(0.4, 0.4) * backbeat()
    wet = reverb(out, rt60=0.8, predelay=0.012, bright=0.5, lowcut=500.0, seed=23)
    out = shelf(out + wet * db(-15), 6000.0, 2.0)
    out = shelf(out, 3500.0, 3.0)  # 基準に合わせて high から上を足す
    return flip(hard_clip(out, 0.4 * np.abs(out).max()))  # 弾いた瞬間の突出をならす


@lru_cache(maxsize=None)
def string_chord(notes: tuple[int, ...]) -> np.ndarray:
    """ゆっくり立ち上がるストリングスの和音 1 小節ぶん。"""
    rng = np.random.default_rng(7000 + 11 * sum(notes))
    n = BAR + int(0.12 * SR)
    out = np.zeros((n, 2))
    for m in notes:
        out += supersaw(midi_hz(m), n, rng, 14.0, 1.0)
    return out * adsr(n, BAR, 0.09, 1.0, 1.0, 0.1)[:, None]


def strings() -> np.ndarray:
    """メロディの後ろに敷くストリングス。長めの残響をかけて奥行きを出し、短く刻む楽器の隙間を埋める。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in THIN or bar in GROOVES:
            continue
        c = chord(bar)
        add(out, string_chord(c.pad[1:] + (c.top,)), bar * BAR)
    cutoff = by_bar(lambda b: 5500.0 if b in FULL else 3200.0)
    level = by_bar(lambda b: 1.0 if b in FULL else 0.9 if b in BREAKS else 0.8 if b in OUTS else 0.65)
    out = svf(out, cutoff, q=0.7, poles=4) * level[:, None]
    out = hp(out, 350.0) * gap()
    out = out * sidechain(0.6, 0.6)
    wet = reverb(out, rt60=2.4, predelay=0.03, bright=0.45, lowcut=400.0, seed=27)
    return flip(out + wet * db(-7))


@lru_cache(maxsize=None)
def stac_note(m: int, gate_n: int) -> np.ndarray:
    """パックのトランスのスタブ 1 音。立ち上がりが速く、2 オクターブ上の倍音が強い。

    サンプルは 8 セントほど高いので、そのぶん下げる。
    """
    return fade(repitch(sampled(f"{TRANCE}/KorStab", m), -0.08)[: gate_n + int(0.03 * SR)], 0.001, 0.03)


def stac() -> np.ndarray:
    """和音を「タン・タタ」と刻むスタブ。アルペジオの 2 オクターブ下で、中低域の動きを足す。

    裏拍を強く弾いて、ベースの刻みに重ねる。ビルドの後半は同じ音を刻み、1 小節ごとに上げる。
    """
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in FULL:
            level = 1.0
        elif bar in OUTS:
            level = 0.9
        elif bar in FLIPS and bar % 16 >= 8:  # フリップ A の後半とフリップ B
            level = 0.8
        else:
            continue
        notes = chord(bar).pad
        for pos, i, vel in STAC:
            if pos < hole(bar):
                add(out, stac_note(notes[i] - 12, int(0.9 * S16)), bar * BAR + pos * S16, level * vel)
    for start in (BUILD1 + 4, BUILD2 + 4):
        for b, pos, length, m in RIFF_BUILD:
            add(out, stac_note(m - 12, int(0.8 * S16)), (start + b) * BAR + pos * S16, 0.6 + 0.12 * b)
    out = hp(out, 250.0) * sidechain(0.4, 0.4) * backbeat()
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.5, lowcut=450.0, seed=46)
    out = out + wet * db(-12)
    return flip(hard_clip(out, 0.6 * np.abs(out).max()))


@lru_cache(maxsize=None)
def acid_note(m: int, accent: bool) -> np.ndarray:
    """レゾナンスの効いたフィルターが閉じていく、アシッドの 1 音。accent は明るく開く。"""
    gate_n = int(0.7 * S16)
    n = gate_n + int(0.02 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    x = np.stack([saw(f * 1.004, n), saw(f * 0.996, n, 0.5)], axis=1)  # 左右でわずかにずらす
    x = svf(x, 260.0 + (3800.0 if accent else 1700.0) * np.exp(-t / 0.045), q=3.5, poles=4)
    return saturate(x * 1.5 / np.abs(x).max(), 2.0) * adsr(n, gate_n, 0.002, 0.1, 0.6, 0.015)[:, None]


def acid() -> np.ndarray:
    """16 分で動くアシッドのライン。ベースと和音の間（200 Hz から上）を埋める。ビルドではフィルターを開いていく。"""
    x = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in FLIPS:
            level = 1.0
        elif bar in SWITCHES:
            level = 0.9
        elif bar in GROOVES or bar in OUTS:
            level = 0.8
        elif bar in BUILDS:  # ビルドでは 8 小節かけて大きくする
            level = 0.6 + 0.05 * (bar % 8)
        elif bar in FULL:
            level = 0.55
        else:
            continue
        root = chord(bar).root + 24
        for pos, c in enumerate(cells(ACID[bar % 2])):
            if c != "." and pos < hole(bar):
                add(x, acid_note(root + (12 if c == "R" else 0), c == "R"), bar * BAR + pos * S16,
                    level * (1.0 if c == "R" else 0.8))
    # イントロの後半とビルドでは、こもった音から開いていく
    cutoff = automate([(0, 700), (IGROOVE, 700), (FLIPA, 5000), (BUILD1 - 0.01, 5000), (BUILD1, 900),
                       (BUILD1 + 7.25, 6000), (DROP1, 5000), (BUILD2 - 0.01, 5000), (BUILD2, 900),
                       (BUILD2 + 7.25, 6000), (DROP2, 5000), (OGROOVE, 5000), (OUTRO, 900), (BARS + TAIL, 900)],
                      log=True)
    x = hp(svf(x, cutoff, q=0.8), 220.0, order=4)
    out = x + delay(x, 3 * S16 / SR, 0.3, 3000.0, repeats=2) * db(-13)
    out = out * gap() * sidechain(0.5, 0.4) * backbeat()
    return flip(hard_clip(out, 0.7 * np.abs(out).max()))


@lru_cache(maxsize=None)
def bell_note(m: int, gate_n: int) -> np.ndarray:
    """FM で作る短いベル 1 音。"""
    n = gate_n + int(0.3 * SR)
    t = np.arange(n) / SR
    f = midi_hz(m)
    mod = np.sin(2 * np.pi * f * 2.0 * t) * (2.4 * np.exp(-t / 0.09) + 0.2)
    x = np.sin(2 * np.pi * f * t + mod) + 0.2 * np.sin(2 * np.pi * f * 7.0 * t) * np.exp(-t / 0.02)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.14)


def bells() -> np.ndarray:
    """ベルの合いの手。フリップではリフを弾き、ドロップではフレーズの終わりに入り、

    ブレイクではフックの形を先に聴かせる。1 音ごとに左右へ振る。
    """
    out = np.zeros((N, 2))
    count = 0

    def put(notes: list[tuple[int, int, int, int]], start_bar: int, gain: float = 1.0) -> None:
        nonlocal count
        for b, pos, length, m in notes:
            hit = pan(bell_note(m, int(length * S16 * 0.8)), 0.45 if count % 2 else -0.45)
            add(out, hit, (start_bar + b) * BAR + pos * S16, gain)
            count += 1

    put(RIFF_HINT, IGROOVE + 4, 0.7)
    put(RIFF_FLIP, FLIPA)
    put(RIFF_FLIP, FLIPA + 8)
    put(RIFF_BREAK, BREAK1 + 4, 0.8)
    put(RIFF_TURN, DROP1 + 7)
    put(RIFF_TURN, DROP1 + 15)
    put(RIFF_SWITCH, SWITCH)
    put(RIFF_FLIP, FLIPB)
    put(RIFF_TURN, FLIPB + 7)  # ブレイクの前の抜きを埋める
    put(RIFF_BREAK, BREAK2 + 4, 0.8)
    put(RIFF_TURN, DROP2 + 7)
    put(RIFF_TURN, DROP2 + 15)
    put(RIFF_FLIP, DOUT, 0.9)
    put(RIFF_HINT, OGROOVE, 0.7)
    out = hp(out, 400.0) * sidechain(0.3, 0.4)
    out = out + delay(out, 3 * S16 / SR, 0.3, 4500.0, repeats=2) * db(-14)
    wet = reverb(out, rt60=1.4, predelay=0.02, bright=0.5, lowcut=500.0, seed=47)
    return flip(shelf(out + wet * db(-11), 6000.0, 2.0))


@lru_cache(maxsize=None)
def plex_chord(notes: tuple[int, ...], gate_n: int) -> np.ndarray:
    """パックの柔らかいスタブを和音に重ねた 1 発。和音の音を左右に並べる。"""
    n = gate_n + int(0.05 * SR)
    out = np.zeros((n, 2))
    for i, m in enumerate(notes):
        add(out, pan(mono(sampled(f"{TRANCE}/PlexStab", m, c4=72))[:n], (-0.6, 0.3, -0.3, 0.6, 0.0)[i % 5]), 0)
    return fade(out, 0.001, 0.05)


def stabs() -> np.ndarray:
    """柔らかい和音のスタブ。フリップではピアノの刻みの頭に重ね、ジャングルへの切り替えでは 1 小節おきに裏から入る。"""
    out = np.zeros((N, 2))
    for bar in range(BARS):
        if bar in FLIPS:
            steps, level = [0, 6, 12], 1.0
        elif bar in OUTS:
            steps, level = [0, 6, 12], 0.7
        elif bar in SWITCHES:
            steps, level = ([0, 6] if bar % 2 == 0 else [3, 10]), 0.9
        elif IGROOVE + 4 <= bar < FLIPA or OGROOVE <= bar < OGROOVE + 4:
            steps, level = [0], 0.6
        else:
            continue
        c = chord(bar)
        for pos in steps:
            if pos < hole(bar):
                add(out, plex_chord(c.pad + (c.top,), int(1.6 * S16)), bar * BAR + pos * S16, level)
    out = saturate(hp(out, 200.0) * gap() * 1.5 / np.abs(out).max(), 1.5)
    out = out * sidechain(0.4, 0.4) * backbeat()
    wet = reverb(out, rt60=1.3, predelay=0.015, bright=0.5, lowcut=400.0, seed=48)
    return flip(out + wet * db(-11))


# ================================================================ 声

AHH_PITCH = 67.19  # 伸ばした「アー」の高さ（実測。G4 より 19 セント高い）


@lru_cache(maxsize=None)
def ahh() -> np.ndarray:
    """伸ばした「アー」の録音。2.2〜6.5 秒が、同じ高さで伸びている部分。"""
    return mono(load(f"{VOX}/other/ahh hard.wav", trim_db=None))


@lru_cache(maxsize=None)
def chop_note(m: int, gate_n: int, take: int) -> np.ndarray:
    """伸ばした声を短く切り出して m の高さにした、声のチョップ 1 音。take で切り出す位置を変える。"""
    ratio = 2.0 ** ((m - AHH_PITCH) / 12.0)
    n = gate_n + int(0.02 * SR)
    start = int((2.5 + 0.4 * (take % 8)) * SR)
    x = repitch(ahh()[start : start + int(n * ratio) + 8], m - AHH_PITCH)[:n]
    return fade(x, 0.002, 0.02)


def chop() -> np.ndarray:
    """声のチョップ。ドロップの 4・12 小節目で、リードが休む 2 拍にだけ答える。"""
    out = np.zeros((N, 2))
    count = 0
    for start in (DROP1 + 3, DROP1 + 11, DROP2 + 3, DROP2 + 11):
        for b, pos, length, m in ANSWER:
            hit = chop_note(m, int(length * S16 * 0.8), count)
            add(out, pan(hit, 0.75 if count % 2 else -0.75), (start + b) * BAR + pos * S16)
            count += 1
    out = hp(out, 300.0)
    out = hard_clip(bitcrush(out, 10.0, 3), 0.6 * np.abs(out).max())  # 粗いサンプラーの鳴り
    wet = reverb(out, rt60=0.7, predelay=0.012, bright=0.55, lowcut=500.0, seed=41)
    out = shelf(out + wet * db(-15), 6000.0, 3.0)
    out = shelf(out, 3500.0, 3.0)  # 基準に合わせて high から上を足す
    return flip(hard_clip(out, 0.7 * np.abs(out).max()))


@lru_cache(maxsize=None)
def phrase(name: str, semis: float, start: float = 0.0, end: float | None = None) -> np.ndarray:
    """歌のフレーズを切り出し（元のファイルでの秒）、semis 半音上げる。速さも一緒に上がる。"""
    x = mono(load(f"{VOX}/{name}", trim_db=None))
    x = x[int(start * SR) : int(end * SR) if end else len(x)]
    return fade(repitch(x, semis), 0.003, 0.03)


def at(seconds: float, semis: float) -> int:
    """元のファイルでの秒を、semis 半音上げたあとのサンプル数にする。"""
    return int(seconds * SR / 2.0 ** (semis / 12.0))


def vox() -> np.ndarray:
    """歌のフレーズ。3〜5 半音上げて G マイナーの音に合わせ、聴かせたい音節を拍に置く。要所だけで鳴らす。

    - "take me on a ride": レ ド | レ→ミ♭。"ride" を E♭の小節の頭に置き、"take me on a" は前の小節からの弱起。
      弱起と "ride" は元の音程の幅が半音に合わないので、別々に切り出して上げ幅を変える。
      フリップ A の頭、ブレイク 1 の頭（ディレイつき）、2 回目のドロップの 9 小節目
    - "carry me away": ミ♭ ド ミ♭ ファ レ ド シ♭。"way" を 3 拍目に置く。ジャングルへの切り替えの 3 小節目
    - "hold on": ミ♭→レ。ブレイク 2 の頭
    - "gotta slow down" と "it's too late": ビルドの最後。テープストップで声ごと減速する
    """
    dry = np.zeros((N, 2))
    echo = np.zeros((N, 2))  # ディレイに送る分

    def say(clip: np.ndarray, bar: int, slot: float, lead_in: int = 0, gain: float = 1.0, send: float = 0.0) -> None:
        """clip の lead_in サンプル目を、bar 小節の 16 分位置 slot に合わせて置く。"""
        start = bar * BAR + int(slot * S16) - lead_in
        wide = double(clip)
        add(dry, wide, start, gain)
        if send:
            add(echo, wide, start, gain * send)

    ride_file = "trance/take me on a ride hard.wav"
    take_me = phrase(ride_file, 3.7, 0.0, 0.53)  # "take me on a"
    ride = phrase(ride_file, 2.8, 0.53, 2.12)
    carry = phrase("other/carry me away hard.wav", 5.0, 0.0, 2.25)
    hold = phrase("other/hold on hard.wav", 5.1)
    gotta = phrase("rock/gotta slow down hard.wav", 5.3)
    late = phrase("trance/it's too late hard.wav", 2.8)

    def take_ride(bar: int, gain: float = 1.0, send: float = 0.0) -> None:
        """"take me on a" を前の小節の終わりに、"ride" を bar 小節の頭に置く。"""
        say(take_me, bar, 0, len(take_me), gain * 1.6, send)  # 小さく録れている弱起を持ち上げる
        say(ride, bar, 0, 0, gain, send)

    take_ride(FLIPA)
    take_ride(BREAK1, send=0.8)  # 弱起は、前の小節の抜きの中で鳴る
    say(gotta, BUILD1 + 7, 0, at(0.046, 5.3))
    say(carry, SWITCH + 2, 8, at(0.84, 5.0))
    say(hold, BREAK2, 0, at(0.062, 5.1), send=0.6)
    say(late, BUILD2 + 7, 0, at(0.063, 2.8))
    take_ride(DROP2 + 8)

    out = saturate(bitcrush(hp(dry, 200.0), 11.0, 2) * 1.6, 2.0)
    wet = delay(hp(echo, 300.0), 3 * S16 / SR, 0.45, 3500.0, repeats=6)
    room = reverb(out + wet, rt60=1.1, predelay=0.02, bright=0.5, lowcut=500.0, seed=42)
    out = shelf(out + wet * db(-6) + room * db(-15), 7000.0, 2.0)
    return flip(shelf(out, 3500.0, 3.0))  # 基準に合わせて high から上を足す


@lru_cache(maxsize=None)
def ahh_chord(notes: tuple[int, ...], n: int) -> np.ndarray:
    """伸ばした声を和音の高さに重ねた、1 小節ぶんの声のパッド。"""
    out = np.zeros((n, 2))
    for i, m in enumerate(notes):
        ratio = 2.0 ** ((m - AHH_PITCH) / 12.0)
        start = int((2.3 + 0.3 * i) * SR)
        x = repitch(ahh()[start : start + int(n * ratio) + 8], m - AHH_PITCH)[:n]
        out += pan(x, (-0.7, 0.7, 0.0)[i % 3])
    return fade(out, 0.03, 0.08)


def voxpad() -> np.ndarray:
    """声の和音。ブレイクだけで伸ばして鳴らす。"""
    n = BAR + int(0.05 * SR)
    out = np.zeros((N, 2))
    for b in sorted(BREAKS):
        add(out, ahh_chord(chord(b).pad[1:], n), b * BAR)
    out = hp(out, 300.0)
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.45, lowcut=400.0, seed=43)
    return flip(shelf(out + wet * db(-10), 8000.0, 2.0))


# ================================================================ パッドと効果音


def pad_chord(notes: tuple[int, ...], n: int, env: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += (x + stereo(sine(f / 2.0, n)) * 0.5) * env[:, None]
    return out


def pad() -> np.ndarray:
    """ブレイクと、頭と終わりで鳴る柔らかいパッド。"""
    rng = np.random.default_rng(13)
    n = BAR + int(0.6 * SR)
    env = adsr(n, BAR, 0.3, 1.0, 0.9, 0.3)
    out = np.zeros((N, 2))
    for b in sorted(BREAKS | THIN):
        add(out, pad_chord(chord(b).pad, n, env, rng), b * BAR)
    n = 3 * BAR
    add(out, pad_chord(chord(BARS).pad, n, adsr(n, int(1.5 * BAR), 0.2, 1.0, 0.9, 1.4), rng), BARS * BAR)
    cutoff = by_bar(lambda b: 2600.0 if b in BREAKS else 1200.0)
    level = by_bar(lambda b: 1.0 if b in BREAKS or b >= BARS else 0.8)
    out = svf(out, cutoff, q=0.8, poles=4) * level[:, None]
    out = hp(out, 200.0) * sidechain(0.5, 0.6)
    wet = reverb(out, rt60=2.5, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return flip(out * db(-2) + wet * db(-8))


def wail(n_bars: int) -> np.ndarray:
    """レ〜ソを 2 小節で 1 往復するサイレン。左右にゆっくり動く。"""
    n = n_bars * BAR
    t = np.arange(n) / BAR
    f = midi_hz(74.0 + 5.0 * (0.5 - 0.5 * np.cos(np.pi * t)))
    x = saw(f, n) * 0.6 + saw(f * 1.006, n, 0.4) * 0.4
    x = saturate(svf(x, 1500.0, q=1.2, mode="bp") * 3.0, 2.0)
    side = 0.4 * np.sin(2 * np.pi * t / 4.0)
    return fade(np.stack([x * (0.5 + side), x * (0.5 - side)], axis=1), 1.5, 1.5)


def siren() -> np.ndarray:
    """サイレンとホーン。遠くのサイレン、加工したアラームのループ、ドロップ前後のホーン、エアホーン。"""
    far = np.zeros((N, 2))
    for b, n_bars, lv in ((INTRO, 8, 0.6), (BREAK1, 8, 1.0), (BREAK2, 8, 1.0), (OUTRO, 10, 0.7)):
        add(far, wail(n_bars), b * BAR, lv)
    far = lp(far, 4000.0)
    far = far * db(-6) + reverb(far, rt60=3.0, predelay=0.03, bright=0.4, lowcut=400.0, seed=44)

    alarm = load(f"{ALARM}/AaS_EchoProcB_170-03.wav", trim_db=None)
    n = int(round(4 * 4 * 60.0 / 170.0 * SR))
    alarm = np.concatenate([alarm, np.zeros((max(0, n - len(alarm)), 2))])[:n]
    alarm = split(reslice(alarm, 4, BAR, steps=2))
    loop = hp(place(alarm, bars((INTRO, IGROOVE), (OUTRO, BARS))), 500.0)
    loop = loop + reverb(loop, rt60=1.5, predelay=0.02, bright=0.5, lowcut=500.0, seed=45) * db(-8)

    hits = np.zeros((N, 2))
    rise = load(f"{HORN}/Ramp Up/FR_SirHornF[up]-G.wav")  # ラからソへ 1.5 秒で上がるホーン
    fall = load(f"{HORN}/Ramp Down/FR_SirHornD[dwn]-G.wav")  # 4 秒かけてソへ落ちていくホーン
    horn = repitch(load(f"{DNB_FX}/Jungle FX Airhorn 02.wav"), -0.5)  # レに合わせたエアホーン
    for b in (BUILD1, BUILD2):
        add(hits, rise, (b + 6) * BAR, 0.8)  # テープストップが始まる所でソに届く
    for b in (DROP1, DROP2):
        add(hits, fall, b * BAR, 0.3)
    for b, pos, lv in ((SWITCH, 0, 0.7), (SWITCH, 6, 0.55), (SWITCH + 4, 0, 0.6), (DROP2 + 8, 0, 0.6)):
        add(hits, fade(horn[: int(4.5 * S16)], 0, 0.05), b * BAR + pos * S16, lv)
    hits = hp(hits, 250.0) * sidechain(0.4, 0.4)
    return flip(far + loop * 0.8 + hits * 1.6)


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
    up(FLIPA, 1, 0.4, 32, False)
    up(BREAK1, 1, 0.4, 34, False)
    up(BUILD1 + 7.25, 7.25, 1.0, 36, True)  # テープストップが始まる所まで
    up(SWITCH, 1, 0.35, 38, False)
    up(FLIPB, 1, 0.35, 40, False)
    up(BREAK2, 1, 0.5, 42, False)
    up(BUILD2 + 7.25, 7.25, 1.1, 44, True)
    up(DROP2 + 8, 1, 0.35, 62, False)
    up(DOUT, 1, 0.35, 46, False)
    up(OGROOVE, 2, 0.5, 48, False)
    up(OUTRO, 1, 0.4, 60, False)
    for b, lv, seed in ((BREAK1, 0.6, 50), (DROP1, 0.8, 52), (BREAK2, 0.6, 54), (DROP2, 0.8, 56), (OUTRO, 0.6, 58)):
        down(b, 3, lv, seed)
    out = hp(out, 220.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=28)
    return flip(out + wet * db(-9))


def car_crash() -> np.ndarray:
    """衝突音。金属の衝突、重い金属音、爆発を重ねてクリップする。"""
    n = int(3.2 * SR)
    x = np.zeros((n, 2))
    add(x, load(f"{IMPACT}/Crashes/Crash 01.wav")[int(0.007 * SR) :], 0)
    add(x, load(f"{IMPACT}/Big Clanks/Big Clank 14.wav"), 0, 0.7)
    add(x, load(f"{IMPACT}/Explosions/Blast 08.wav")[int(0.06 * SR) :], 0, 0.6)
    return fade(hard_clip(x * 1.6 / np.abs(x).max(), 1.0), 0, 1.5)


def impact() -> np.ndarray:
    """ビルドの最後の衝突音、セクションの頭のシンバル、ブレイクの低い「ドーン」、リバースシンバル。

    テープストップと切り貼りはかけない。止まったあとの無音に、衝突音だけが残る。
    """
    cymbal = load(f"{HITS}/D_B Cymbal 15.wav")
    dry = np.zeros((N, 2))
    for b, lv in ((IGROOVE, 0.6), (FLIPA, 0.8), (FLIPA + 8, 0.5), (DROP1, 1.0), (DROP1 + 8, 0.6), (SWITCH, 0.8),
                  (FLIPB, 0.7), (DROP2, 1.0), (DROP2 + 8, 0.6), (DOUT, 0.7), (OGROOVE, 0.6), (OUTRO, 0.5),
                  (BARS, 1.0)):
        add(dry, hp(cymbal, 400.0), b * BAR, lv * 0.5)
    crash = hp(car_crash(), 60.0)
    for b in (BUILD1 + 7, BUILD2 + 7):
        add(dry, crash, b * BAR + CRASH_AT * S16, 0.65)  # ピークはキックより低く保つ
    for b in (BREAK1, BREAK2, BARS):  # 低い「ドーン」
        n = int(2.0 * SR)
        t = np.arange(n) / SR
        boom = sine(38.0 + 50.0 * np.exp(-t / 0.12), n) * np.exp(-t / 0.5)
        add(dry, stereo(fade(boom, 0.002, 0.3)), b * BAR, 0.5)
    wet = reverb(dry, rt60=2.2, predelay=0.0, bright=0.55, lowcut=300.0, seed=29)
    out = dry + wet * db(-10)
    # リバース: 残響つきのシンバルを逆再生して、セクションの頭で終わらせる
    n = 2 * BAR
    src = np.zeros((n, 2))
    add(src, hp(cymbal, 500.0), 0)
    src = src + reverb(src, rt60=2.5, bright=0.6, lowcut=500.0, seed=31)
    rev = fade(src[::-1], 0.3, 0.004) * 0.4
    for b in (IGROOVE, FLIPA, BREAK1, SWITCH, FLIPB, BREAK2, DOUT, OUTRO, BARS):
        add(out, rev, b * BAR - n)
    return out * sidechain(0.6, 0.5)  # ドロップに残る余韻は、キックの瞬間だけ沈める


# ================================================================ ミックス


DROP = (DROP1, DROP1 + 16)
FLIP = (FLIPA, FLIPA + 16)
BREAK = (BREAK1, BUILD1)
ROLL = (BUILD1 + 4, BUILD1 + 7)

TRACKS = [
    Part("Kick", kick, -15.5, DROP, 14, 4),
    Part("Snare", snare, -17.0, DROP, 15, 4),
    Part("Hats", hats, -16.0, DROP, 17, 4),
    Part("Break", breaks, -13.0, DROP, 16, 8),
    Part("Perc", perc, -20.0, DROP, 3, 4),
    Part("Fills", fills, -24.0, ROLL, 28, 8),
    Part("Sub", sub, -22.0, DROP, 9, 8),
    Part("Bass", bass, -19.5, DROP, 22, 8),
    Part("Drone", drone, -24.0, DROP, 8, 8),
    Part("Reese", reese, -17.0, (SWITCH, FLIPB), 10, 8),
    Part("Chords", chords, -14.0, DROP, 24, 8),
    Part("Strings", strings, -21.0, DROP, 23, 8),
    Part("Piano", piano, -16.5, FLIP, 18, 8),
    Part("Stab", stabs, -19.0, FLIP, 11, 8),
    Part("Lead", lead, -14.5, DROP, 12, 8),
    Part("Arp", arp, -19.0, DROP, 21, 8),
    Part("Stac", stac, -18.0, DROP, 5, 8),
    Part("Acid", acid, -17.5, FLIP, 4, 8),
    Part("Bell", bells, -20.0, (FLIPA + 2, FLIPA + 4), 20, 8),
    Part("Chop", chop, -18.0, (DROP1 + 3, DROP1 + 4), 13, 8),
    Part("Vox", vox, -14.5, (FLIPA, FLIPA + 1), 26, 8),
    Part("VoxPad", voxpad, -20.0, BREAK, 25, 8),
    Part("Pad", pad, -26.0, BREAK, 19, 8),
    Part("Siren", siren, -28.0, BREAK, 2, 8),
    Part("Riser", riser, -25.0, ROLL, 41, 8),
    Part("Impact", impact, -33.0, DROP, 27, 8),
]
