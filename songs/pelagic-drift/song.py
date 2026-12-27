"""「Pelagic Drift」: 172 BPM / F マイナーの Liquid Funk（Jungle / DnB / Electronica）。

空を飛ぶような開放感と、透き通った海の中を滑空するような浮遊感・疾走感を両立させた、
エモーショナルで音数密度の高い Liquid Funk。ボーカルチョップは使わず、生楽器の響きと
シンセ、ジャングル／DnB ブレイクビーツ、エレクトロニカの細かなパーカッションの重なりで厚みを出す。

DJ でつなげる構成（頭 24 小節と終わり 24 小節に、ドラムとベース中心のつなぎしろ）。
展開:
  Intro (8) → Intro Groove (16) → Flow A (8) → Breakdown 1 (8) → Build 1 (8) →
  Drop 1 (16: 後半でライドとグリッチ打楽器・ビブラフォン対旋律が加わる) → Roller (8) →
  Breakdown 2 (8) → Build 2 (8) → Drop 2 (16) → Drop 2 Climax (8) → Drop 2 Out (8) →
  Outro Groove (16) → Outro (8) → End (4)

- コード進行は 8 小節 1 周:
  Fm9 → Abmaj9 → Eb6/9 → Bbm9(→Cm7/G) → Dbmaj9/F → Ebadd9/G → Abmaj9 → Bbm9→Cm7/G。
  サブベースは Eb1〜Bb1（38.9〜58.3 Hz）の純粋なサブ帯域に収め、後半 4 小節で F→G→Ab→Bb と上昇する。
- メロディは 16 分 1〜2 個ぶんの短い音を表拍中心で刻み、フレーズ終わりに休符と抜きを置く。
  G–Ab、C–Db、E–F の半音の動きを取り入れ、ペンタトニックの単調さを避ける。
- リズムは 172 BPM のタイトなツーステップのキック＆スネアを核に、175 BPM DnB ブレイク、
  172 BPM ジャングルブレイク、174 BPM グリッチパーカッションを高域で重ねる。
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
    double,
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
    stutter,
    supersaw,
    svf,
    widen,
)

TITLE = "Pelagic Drift"
GRID = Grid(172, bars=144, tail=4)
LIMITER = (6.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (48, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
INTRO = 0
IGROOVE = 8
FLOWA = 24
BREAK1 = 32
BUILD1 = 40
DROP1 = 48
ROLLER = 64
BREAK2 = 72
BUILD2 = 80
DROP2 = 88
CLIMAX = 104
DOUT = 112
OGROOVE = 120
OUTRO = 136

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", INTRO, 8),
    ("Intro Groove", IGROOVE, 16),
    ("Flow A", FLOWA, 8),
    ("Breakdown 1", BREAK1, 8),
    ("Build 1", BUILD1, 8),
    ("Drop 1", DROP1, 16),
    ("Roller", ROLLER, 8),
    ("Breakdown 2", BREAK2, 8),
    ("Build 2", BUILD2, 8),
    ("Drop 2", DROP2, 16),
    ("Drop 2 Climax", CLIMAX, 8),
    ("Drop 2 Out", DOUT, 8),
    ("Outro Groove", OGROOVE, 16),
    ("Outro", OUTRO, 8),
    ("End", BARS, TAIL),
]

# セクション集合
DROPS = set(bars((DROP1, ROLLER), (DROP2, DOUT)))
ALL_BEATS = set(bars((IGROOVE, BREAK1), (DROP1, BREAK2), (DROP2, OUTRO)))
FULL_GROOVE = set(bars((DROP1, BREAK2), (DROP2, OGROOVE)))
CLIMAX_BARS = set(bars((DROP1 + 8, ROLLER), (DROP2 + 8, DOUT)))
BREAKS = set(bars((BREAK1, BUILD1), (BREAK2, BUILD2)))
BUILDS = set(bars((BUILD1, DROP1), (BUILD2, DROP2)))

# リズム隊が黙る「抜き」: {小節: 黙り始める 16 分位置}
HOLES = {
    FLOWA + 7: 12,
    BUILD1 + 7: 8,
    DROP1 + 7: 12,
    DROP1 + 15: 12,
    ROLLER + 7: 12,
    BUILD2 + 7: 8,
    DROP2 + 7: 12,
    DROP2 + 15: 12,
    CLIMAX + 7: 12,
    DOUT + 7: 12,
}


def hole(bar: int) -> int:
    return HOLES.get(bar, 16)


@lru_cache(maxsize=None)
def gap() -> np.ndarray:
    """抜きの間だけ 0 になるゲイン。残響をかける前の音に掛けて余韻だけを残す。"""
    g = np.ones(N)
    ramp = int(0.004 * SR)
    for b, pos in HOLES.items():
        start = b * BAR + pos * S16
        g[start - ramp : start] = np.linspace(1.0, 0.0, ramp)
        g[start : (b + 1) * BAR] = 0.0
    return g[:, None]


# ================================================================ 楽譜の道具

PITCH = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def note(name: str) -> int:
    """音名（"f4"、"ab4"、"db5"）を MIDI ノートにする。c4 = 60。"""
    pc, rest = PITCH[name[0]], name[1:]
    while rest[0] in "b#":
        pc += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + pc


def cells(text: str) -> list[str]:
    out = text.replace("|", " ").split()
    assert len(out) == 16, text
    return out


def runs(text: str) -> list[tuple[int, int, str]]:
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
    return [(b, pos, length, note(c)) for b, text in enumerate(rows) for pos, length, c in runs(text)]


# ================================================================ ハーモニーとメロディ


class Chord(NamedTuple):
    sub: int          # 前半（あるいは全体）のサブベース MIDI (Eb1=27 .. Bb1=34)
    sub2: int         # 後半（3〜4拍目）のサブベース MIDI（ターンアラウンド用）
    bass: int         # 中域リースベース MIDI
    bass2: int        # 後半の中域ベース MIDI
    pad: list[int]    # 中心となる和音（5音・9th/maj7/6-9）
    top: list[int]    # スーパーソウの上層
    arp: list[int]    # ハープ・アルペジオ構成音（6音）


# 8 小節のコード進行（F マイナー）:
# Fm9 → Abmaj9 → Eb6/9 → Bbm9(→Cm7/G) → Dbmaj9/F → Ebadd9/G → Abmaj9 → Bbm9→Cm7/G
CHORDS = [
    Chord(29, 29, 41, 41, [53, 56, 60, 63, 67], [72, 75, 79], [65, 68, 72, 75, 79, 80]),
    Chord(32, 32, 44, 44, [56, 60, 63, 67, 70], [72, 75, 79], [68, 72, 75, 79, 82, 84]),
    Chord(27, 27, 39, 39, [55, 58, 60, 63, 65], [70, 75, 77], [63, 67, 70, 72, 77, 79]),
    Chord(34, 31, 46, 43, [58, 61, 65, 68, 72], [73, 77, 80], [65, 68, 70, 73, 77, 80]),
    Chord(29, 29, 41, 41, [53, 56, 61, 63, 68], [72, 75, 77], [65, 68, 72, 73, 77, 80]),
    Chord(31, 31, 43, 43, [55, 58, 63, 65, 70], [70, 75, 79], [67, 70, 75, 77, 79, 82]),
    Chord(32, 32, 44, 44, [56, 60, 63, 67, 70], [75, 79, 82], [68, 72, 75, 79, 82, 84]),
    Chord(34, 31, 46, 43, [55, 60, 63, 67, 70], [72, 75, 79], [67, 70, 72, 75, 79, 82]),
]

# メインメロディ（8 小節）: 16 分 1〜2 個ぶんの短い音を表拍中心で刻み、休符を明確に置く。
# G–Ab、C–Db、E–F の半音の動きを含める。
MELODY_MAIN = seq(
    "c5  .  eb5 .  | g5  .  f5  eb5 | c5  .  ab4 g4 | ab4 .  .   .  ",
    "bb4 .  c5  .  | eb5 .  g5  f5  | eb5 .  c5  .  | .   .  .   .  ",
    "f5  .  eb5 .  | c5  .  bb4 g4  | bb4 .  c5  .  | eb5 .  .   .  ",
    "db5 .  c5  .  | bb4 .  ab4 g4  | ab4 .  .   .  | .   .  g4  ab4",
    "c5  .  db5 .  | eb5 .  f5  eb5 | c5  .  ab4 .  | c5  .  .   .  ",
    "eb5 .  f5  .  | g5  .  bb5 g5  | f5  .  eb5 .  | g5  .  .   .  ",
    "ab5 .  g5  .  | eb5 .  c5  eb5 | g5  .  f5  .  | eb5 .  c5  .  ",
    "db5 .  c5  .  | bb4 .  g4  ab4 | g4  .  e4  .  | .   .  .   .  ",
)

# ドロップ 2 のクライマックス用（より高く駆け上がり、7 小節目だけ裏拍シンコペーションを入れる）
MELODY_CLIMAX = seq(
    "c5  .  eb5 .  | g5  .  ab5 g5  | f5  .  eb5 c5 | eb5 .  .   .  ",
    "eb5 .  g5  .  | bb5 .  ab5 g5  | eb5 .  c5  .  | .   .  .   .  ",
    "f5  .  g5  .  | eb5 .  c5  bb4 | c5  .  eb5 .  | g5  .  .   .  ",
    "ab5 .  g5  .  | f5  .  db5 c5  | bb4 .  .   .  | .   .  c5  db5",
    "eb5 .  f5  .  | ab5 .  g5  f5  | eb5 .  db5 c5 | eb5 .  .   .  ",
    "g5  .  bb5 .  | c6  .  bb5 g5  | f5  .  eb5 .  | g5  .  .   .  ",
    "c6  .  bb5 .  | ab5 .  g5  eb5 | g5  .  f5  .  | eb5 .  c5  .  ",
    ".   db5 c5 .  | bb4 .  ab4 g4  | g4  .  e4  .  | .   .  .   .  ",
)

# ビブラフォンの結晶的な対旋律（リードが休む拍で応える、高音域の繊細な 16 分モチーフ）
VIBES_COUNTER = seq(
    ".   .  .   .  | .   .  .   .   | .   .  .   .  | g5  .  eb5 c5 ",
    ".   .  .   .  | .   .  .   .   | .   .  g5  .  | bb5 .  g5  eb5",
    ".   .  .   .  | .   .  .   .   | .   .  .   .  | f5  .  g5  bb5",
    ".   .  .   .  | .   .  .   .   | c6  .  ab5 .  | f5  .  .   .  ",
    ".   .  .   .  | .   .  .   .   | .   .  .   .  | ab5 .  f5  db5",
    ".   .  .   .  | .   .  .   .   | .   .  .   .  | bb5 .  g5  eb5",
    ".   .  .   .  | .   .  .   .   | .   .  .   .  | c6  .  g5  eb5",
    ".   .  .   .  | .   .  .   .   | .   .  g5  .  | c6  .  .   .  ",
)

# ブレイクダウンでビブラフォンが鳴らす、透明感のある導入モチーフ
VIBES_BREAK = seq(
    "c5  .  g5  .  | eb5 .  .   .   | f5  .  eb5 .  | c5  .  .   .  ",
    "eb5 .  g5  .  | bb5 .  .   .   | g5  .  eb5 .  | .   .  .   .  ",
    "f5  .  eb5 .  | c5  .  bb4 .   | g4  .  bb4 .  | eb5 .  .   .  ",
    "db5 .  c5  .  | bb4 .  ab4 .   | g4  .  .   .  | .   .  .   .  ",
    "c5  .  db5 .  | f5  .  eb5 .   | c5  .  ab4 .  | .   .  .   .  ",
    "eb5 .  g5  .  | bb5 .  g5  .   | f5  .  eb5 .  | .   .  .   .  ",
    "ab5 .  g5  .  | eb5 .  c5  .   | g5  .  eb5 .  | c5  .  .   .  ",
    "db5 .  c5  .  | bb4 .  g4  .   | c5  .  .   .  | .   .  .   .  ",
)

# ================================================================ 素材パス

DNB175 = "packs/musicradar-dnb-175/musicradar-drumnbass-175bpm"
DNB170 = "packs/musicradar-dnb-170/musicradar-drumnbass-170bpm"
DNB_ESS = "packs/musicradar-dnb-essentials/D_B Essentials"
JUNGLE172 = "packs/musicradar-jungle/musicradar-90s-jungle-samples/172bpm"
GLITCH174 = "packs/musicradar-glitch-drums/musicradar-glitch-drums-samples/174bpm"
VCSL_FM = "packs/vcsl/Electrophones/TX81Z/FM Piano"
VCSL_HARP = "packs/vcsl/Chordophones/Composite Chordophones/Concert Harp"
VCSL_VIBE_SOFT = "packs/vcsl/Idiophones/Struck Idiophones/Vibraphone/Soft Mallets"
VCSL_VIBE_BOW = "packs/vcsl/Idiophones/Struck Idiophones/Vibraphone/Bowed"


# ================================================================ キックの配置とサイドチェイン

def _kick_positions(bar: int) -> list[int]:
    """その小節でキックが鳴る 16 分位置。Liquid DnB の基本ツーステップ (0, 10) を軸に変化させる。"""
    if bar in BREAKS or bar >= OUTRO + 4:
        return []
    if bar in BUILDS:
        rel = bar - (BUILD1 if bar < DROP1 else BUILD2)
        if rel < 4:
            return [0, 10]
        return []  # ビルド後半はスネアロールに譲る
    if bar < IGROOVE:
        return [0] if bar >= 4 else []  # イントロ後半から軽く 1 拍目だけ入る
    if bar >= OUTRO:
        return [0, 10]
    h = hole(bar)
    # フレーズ終わりやクライマックスで繊細なシンコペーション変化
    if bar in CLIMAX_BARS and bar % 4 == 3:
        pts = [0, 6, 10]
    elif bar in DROPS and bar % 8 == 3:
        pts = [0, 10, 14]
    elif bar in DROPS and bar % 8 == 7:
        pts = [0, 8, 10]
    else:
        pts = [0, 10]
    return [p for p in pts if p < h]


KICK_BEATS = [
    b * 4 + p / 4.0
    for b in range(BARS)
    for p in _kick_positions(b)
]


def sidechain(depth: float, release: float = 0.55) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム・ブレイクビーツ


def kick() -> np.ndarray:
    """タイトで丸みのある Liquid DnB キック。46 Hz 基音のサイン胴鳴り + DnB キックのクリック層。"""
    n = int(0.24 * SR)
    t = np.arange(n) / SR
    freq = 46.0 + 135.0 * np.exp(-t / 0.032) + 480.0 * np.exp(-t / 0.0045)
    body = saturate(sine(freq, n) * np.exp(-t / 0.095), 1.45)
    body = bell(body, 260.0, -4.5, 1.0)
    click = hp(mono(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepAHit-Kick01.wav"))[:n], 240.0)
    hit = body.copy()
    add(hit, click, 0, 0.48)
    hit = fade(hp(hit, 28.0), 0.0003, 0.035)
    hit = soft_clip(hit, 0.78 * max(float(np.abs(hit).max()), 1e-6))
    out = np.zeros(N)
    for b in range(BARS):
        lv = (
            db(-3.0) if b < IGROOVE or b >= OUTRO
            else db(-1.5) if b < FLOWA or b >= OGROOVE
            else 1.0
        )
        for p in _kick_positions(b):
            vel = lv * (0.92 if p == 10 else 0.85 if p in (6, 14) else 1.0)
            add(out, hit, b * BAR + p * S16, vel)
    return stereo(out)


def snare() -> np.ndarray:
    """キレの良い Liquid DnB スネア。200 Hz パンチ + 抜けの良いトップ + 繊細なゴーストノート。"""
    punch = fade(load(f"{DNB_ESS}/Drum Hits/D_B Snare 01.wav")[: int(0.18 * SR)], 0, 0.05)
    body = fade(hp(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepBHit-Snare01.wav")[: int(0.24 * SR)], 170.0), 0, 0.06)
    crack = fade(hp(load(f"{DNB_ESS}/Drum Hits/Jungle Snare 06.wav")[: int(0.16 * SR)], 900.0), 0, 0.05)

    main_hit = np.zeros((int(0.26 * SR), 2))
    add(main_hit, punch, 0, 0.72)
    add(main_hit, body, 0, 0.82)
    add(main_hit, crack, 0, 0.42)
    main_hit = hp(main_hit, 150.0)

    ghost_hit = fade(hp(load(f"{DNB_ESS}/Drum Hits/Jungle Snare 01.wav")[: int(0.10 * SR)], 350.0), 0, 0.04)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b < IGROOVE or b in BREAKS or b in BUILDS or b >= OUTRO + 4:
            continue
        h = hole(b)
        lv = db(-2.5) if b >= OUTRO else db(-1.2) if (b < FLOWA or b >= OGROOVE) else 1.0
        for p in (4, 12):
            if p < h:
                add(out, main_hit, b * BAR + p * S16, lv * (1.0 if p == 4 else 0.96))
        # ゴーストスネア（Liquid Funk 特有の滑らかなうねり）
        if b in FULL_GROOVE or b in bars((FLOWA, BREAK1)):
            for p, v in ((7, 0.24), (9, 0.20), (15, 0.26)):
                if p < h:
                    add(out, ghost_hit, b * BAR + p * S16, lv * v)
    out *= gap()
    wet = reverb(out, rt60=0.85, predelay=0.012, bright=0.6, lowcut=550.0, seed=11)
    out = hp(out + wet * db(-12.5), 160.0)
    return soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))


def _load_break(path: str, src_bpm: float, bars_len: int) -> np.ndarray:
    """ブレイクビーツを無音トリムなしで読み込み、GRID.bar に reslice する。"""
    raw = load(path, trim_db=None)
    src_bar = int(round(SR * 60.0 / src_bpm * 4.0))
    trimmed = raw[: bars_len * src_bar]
    if abs(src_bpm - GRID.bpm) < 0.25:
        out = np.zeros((bars_len * BAR, 2))
        n = min(len(trimmed), len(out))
        out[:n] = trimmed[:n]
        return out
    return reslice(trimmed, bars_len, BAR, steps=16)


def liquid_break() -> np.ndarray:
    """滑らかに疾走する 175 BPM DnB ブレイクビーツ層（高域中心、低域はキックに譲る）。"""
    b_roll = _load_break(f"{DNB175}/Beats/Breakbeats/DnBk2BreakbeatB175-01.wav", 175.0, 2)
    b_var = _load_break(f"{DNB175}/Beats/Breakbeats/DnBk2BreakbeatB175-02.wav", 175.0, 2)
    b_tight = _load_break(f"{DNB175}/Beats/Breakbeats/DnBk2BreakbeatA175-01.wav", 175.0, 2)

    s_roll = split(b_roll)
    s_var = split(b_var)
    s_tight = split(b_tight)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b in BREAKS:
            continue
        if b in BUILDS:
            rel = b - (BUILD1 if b < DROP1 else BUILD2)
            seg = s_tight[b % 2] * (0.35 + 0.55 * rel / 8.0)
            add(out, seg, b * BAR)
            continue
        if b < IGROOVE:
            # イントロはフィルターを閉じて薄く鳴らす
            add(out, s_tight[b % 2], b * BAR, 0.55)
            continue
        if b >= OUTRO:
            add(out, s_tight[b % 2], b * BAR, 0.75 * (1.0 - (b - OUTRO) / 10.0))
            continue
        if b in FULL_GROOVE and b % 4 == 3:
            add(out, s_var[b % 2], b * BAR, 1.0)
        elif b in FULL_GROOVE or b in bars((FLOWA, BREAK1)):
            add(out, s_roll[b % 2], b * BAR, 1.0)
        else:
            add(out, s_tight[b % 2], b * BAR, 0.85)

    out *= gap()
    cutoff = automate([
        (0, 1400), (8, 5500), (8.01, 14000), (40, 14000),
        (40.01, 1600), (47.5, 11000), (48, 16000), (80, 16000),
        (80.01, 1800), (87.5, 13000), (88, 16000), (136, 14000),
        (144, 1500), (BARS + TAIL, 1200),
    ], log=True)
    out = svf(out, cutoff, q=0.75)
    out = hp(out, 220.0)
    out = widen(out, 1.35, above=700.0)
    out *= sidechain(0.32, 0.35)
    out = soft_clip(out, 0.52 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10000.0, 2.0)


def jungle_break() -> np.ndarray:
    """172 BPM ジャングルブレイク（原速）。ドロップ・ローラー・フレーズ末尾のチョップで複雑さを出す。"""
    ja1 = split(_load_break(f"{JUNGLE172}/Jungle_BeatA_172_01.wav", 172.0, 2))
    ja2 = split(_load_break(f"{JUNGLE172}/Jungle_BeatA_172_02.wav", 172.0, 2))
    jd1 = split(_load_break(f"{JUNGLE172}/Jungle_BeatD_172_01.wav", 172.0, 2))
    jd2 = split(_load_break(f"{JUNGLE172}/Jungle_BeatD_172_02.wav", 172.0, 2))

    # ジャングル特有の 16 分スライス並び替え（1 小節のチョップ・バリエーション）
    def chop_bar(seg: np.ndarray, order: list[int]) -> np.ndarray:
        y = np.zeros((BAR, 2))
        for dst_i, src_i in enumerate(order):
            piece = seg[src_i * S16 : (src_i + 1) * S16]
            add(y, fade(piece, 0.001, 0.003), dst_i * S16)
        return y

    chop_a = chop_bar(jd1[0], [0, 1, 2, 3, 4, 5, 4, 5, 10, 11, 12, 13, 12, 13, 12, 13])
    chop_b = chop_bar(jd2[1], [0, 1, 4, 5, 4, 6, 7, 8, 10, 11, 4, 5, 12, 13, 14, 15])

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b in bars((FLOWA, BREAK1)):
            add(out, ja1[b % 2], b * BAR, 0.65)
        elif b in bars((DROP1, ROLLER)):
            if b % 8 == 7:
                add(out, chop_a, b * BAR, 0.95)
            elif b % 4 == 3:
                add(out, jd1[b % 2], b * BAR, 0.9)
            else:
                add(out, ja2[b % 2], b * BAR, 0.8)
        elif b in bars((ROLLER, BREAK2)):
            # ローラー区間はジャングルブレイクを前面に出してうねらせる
            add(out, jd1[b % 2] if b % 2 == 0 else jd2[b % 2], b * BAR, 1.0)
        elif b in bars((DROP2, DOUT)):
            if b % 8 == 7:
                add(out, chop_b, b * BAR, 0.85)
            elif b in CLIMAX_BARS and b % 4 == 3:
                add(out, chop_a, b * BAR, 0.82)
            else:
                add(out, jd1[b % 2] if b >= CLIMAX else ja1[b % 2], b * BAR, 0.78)
        elif b in bars((DOUT, OGROOVE)):
            add(out, ja1[b % 2], b * BAR, 0.75)

    out *= gap()
    out = hp(out, 280.0)
    out = bell(out, 2400.0, -2.0, 1.0)
    out = widen(out, 1.25, above=800.0)
    out *= sidechain(0.35, 0.35)
    return soft_clip(out, 0.45 * max(float(np.abs(out).max()), 1e-6))


def hats() -> np.ndarray:
    """16 分の繊細なローリングハット + オープンハット + シェイカー。"""
    rng = np.random.default_rng(102)
    closed1 = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 04.wav")[: int(0.05 * SR)], 1200.0), 0, 0.02)
    closed2 = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 09.wav")[: int(0.05 * SR)], 1200.0), 0, 0.02)
    opened = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 12.wav")[: int(0.18 * SR)], 1500.0), 0, 0.06)
    shaker = fade(hp(load(f"{DNB170}/Drum Kits/Drum Hits A/DnBk1DHitA-Shaker01.wav")[: int(0.08 * SR)], 1800.0), 0, 0.03)

    loop_h = np.zeros((4 * BAR, 2))
    loop_sh = np.zeros((4 * BAR, 2))
    vel_pat = [0.75, 0.30, 0.58, 0.36, 0.45, 0.32, 0.65, 0.34,
               0.72, 0.28, 0.55, 0.38, 0.42, 0.30, 0.68, 0.40]
    for i in range(64):
        v = vel_pat[i % 16] * rng.uniform(0.88, 1.08)
        hit = closed1 if i % 2 == 0 else closed2
        jitter = int(rng.uniform(0, 0.0012) * SR)
        add(loop_h, pan(mono(hit), 0.22 if i % 2 == 0 else -0.18), i * S16 + jitter, v)
        if i % 8 == 6:
            add(loop_h, pan(mono(opened), -0.26), i * S16, 0.52 * rng.uniform(0.9, 1.05))
        sv = [0.85, 0.35, 0.62, 0.42][i % 4] * rng.uniform(0.88, 1.08)
        add(loop_sh, pan(mono(shaker), 0.32), i * S16 + int(rng.uniform(0, 0.0018) * SR), sv)

    out = place(split(loop_h), bars((INTRO, BREAK1), (DROP1, BREAK2), (DROP2, BARS)))
    out += place(split(loop_sh), bars((IGROOVE + 8, BREAK1), (DROP1, BREAK2), (DROP2, OGROOVE + 8))) * 0.58
    out *= gap()
    level = automate([
        (0, 0.45), (8, 0.85), (24, 1.0), (136, 1.0), (144, 0.2), (BARS + TAIL, 0.0),
    ])
    out = hp(out * level[:, None], 900.0)
    out = soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10500.0, 3.5)


def ride_glitch() -> np.ndarray:
    """疾走爽快感を押し上げる 8 分ライドシンバル + エレクトロニカ的な 174 BPM グリッチ微細パーカッション。"""
    rng = np.random.default_rng(103)
    ride = fade(hp(load(f"{DNB170}/Drum Kits/Drum Hits A/DnBk1DHitA-Ride02.wav")[: int(0.32 * SR)], 1200.0), 0, 0.14)
    loop_ride = np.zeros((4 * BAR, 2))
    for i in range(64):
        if i % 2 == 0:
            v = (0.85 if i % 4 == 2 else 0.50) * rng.uniform(0.92, 1.06)
            add(loop_ride, pan(mono(ride), -0.28), i * S16, v)
        elif i % 16 == 15:
            add(loop_ride, pan(mono(ride), -0.22), i * S16, 0.35)

    # エレクトロニカ風の微細グリッチパーカッション（1.8 kHz 以上だけを残して繊細な粒立ちにする）
    g1 = _load_break(f"{GLITCH174}/GD_BeatProcH_174-01.wav", 174.0, 1)
    g2 = _load_break(f"{GLITCH174}/GD_BeatProcE_174-01.wav", 174.0, 1)
    g_pair = [hp(g1, 1800.0), hp(g2, 1800.0)]

    out = place(split(loop_ride), bars((DROP1 + 8, ROLLER), (DROP2, OGROOVE))) * 0.85
    out += place(g_pair, bars((FLOWA, BREAK1), (DROP1 + 4, BREAK2), (DROP2, DOUT))) * 0.55
    out *= gap()
    out = widen(out, 1.4, above=1200.0)
    out = hp(out, 1100.0)
    out = soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10500.0, 3.5)


def fills() -> np.ndarray:
    """ビルドアップのスネアロール、ジャングル風の細かいフィル、区切りのトム／スネア。"""
    sn = fade(hp(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepAHit-Snare01.wav")[: int(0.18 * SR)], 180.0), 0, 0.05)
    jsn = fade(hp(load(f"{DNB_ESS}/Drum Hits/Jungle Snare 01.wav")[: int(0.15 * SR)], 220.0), 0, 0.05)
    tom_hi = fade(load("One Shots/Drums/Tom/Tom 909 Hi.aif")[: int(0.24 * SR)], 0, 0.08)
    tom_mid = fade(load("One Shots/Drums/Tom/Tom 909 Mid.aif")[: int(0.28 * SR)], 0, 0.08)
    out = np.zeros((N, 2))

    def build_roll(start_bar: int, intense: bool) -> None:
        steps: list[float] = []
        for bar in range(8):
            div = [4, 4, 8, 8, 16, 16, 16, 32][bar]
            # 最後の小節は後半 2 拍を空けてドロップ前の息継ぎを作る
            count = div if bar < 7 else div // 2
            for i in range(count):
                steps.append(bar * 16 + i * 16 / div)
        for pos in steps:
            prog = pos / 120.0
            hit = repitch(sn, 6.0 * prog**2)
            vel = (0.22 + 0.72 * prog**1.4) * (1.0 if (pos * 2) % 2 == 0 else 0.78)
            start = start_bar * BAR + int(pos * S16)
            add(out, hit, start, vel)
            if intense and prog > 0.55 and pos % 2 == 0:
                add(out, repitch(jsn, 4.0 * prog), start, vel * 0.45)

    build_roll(BUILD1, intense=False)
    build_roll(BUILD2, intense=True)

    def rush_fill(bar: int, positions: list[float], pitch_rise: float = 2.0) -> None:
        for k, pos in enumerate(positions):
            p = k / max(1, len(positions) - 1)
            add(out, repitch(jsn, pitch_rise * p), bar * BAR + int(pos * S16), 0.42 + 0.45 * p)

    def tom_fill(bar: int) -> None:
        for pos, tom, p in ((12, tom_hi, -0.35), (13, tom_hi, -0.15), (14, tom_mid, 0.15), (15, tom_mid, 0.35)):
            add(out, pan(mono(tom), p), bar * BAR + pos * S16, 0.55)

    rush_fill(FLOWA + 7, [12, 13, 14, 14.5, 15, 15.5], 3.0)
    rush_fill(DROP1 + 7, [12, 13, 14, 15], 2.5)
    tom_fill(DROP1 + 15)
    rush_fill(ROLLER + 7, [12, 13, 14, 14.5, 15], 3.5)
    rush_fill(DROP2 + 7, [12, 13, 14, 15], 2.5)
    rush_fill(DROP2 + 15, [12, 13, 13.5, 14, 14.5, 15, 15.5], 4.5)
    tom_fill(CLIMAX + 7)
    rush_fill(DOUT + 7, [12, 14, 15], 1.5)

    wet = reverb(out, rt60=1.2, predelay=0.01, bright=0.55, lowcut=450.0, seed=12)
    return hp(out + wet * db(-12), 180.0)


# ================================================================ ベース


def sub() -> np.ndarray:
    """深く滑らかな Liquid サブベース（38.9〜58.3 Hz）。小節ごとに位相 0 から開始し、
    ターンアラウンドでは滑らかにピッチグライドする。"""
    x = np.zeros(N)
    for b in range(BARS):
        if b < IGROOVE or b in BREAKS or b >= OUTRO + 4:
            continue
        if b in BUILDS:
            rel = b - (BUILD1 if b < DROP1 else BUILD2)
            if rel >= 4:
                continue
        c = CHORDS[b % 8]
        f1, f2 = midi_hz(c.sub), midi_hz(c.sub2)
        if f1 == f2:
            seg = sine(f1, BAR)
        else:
            # 後半 2 拍へ 60 ms で滑らかにグライド
            freqs = np.full(BAR, f1)
            mid_i = 2 * BEAT
            glide = int(0.06 * SR)
            freqs[mid_i : mid_i + glide] = np.geomspace(f1, f2, glide)
            freqs[mid_i + glide :] = f2
            seg = sine(freqs, BAR)
        # ほんのり温かみのある 2 倍音（-18 dB）を混ぜて小型スピーカーでも存在感を保つ
        # 音程差によるピークの偏りを抑えるため、高いサブ音（Bb1 など）はわずかに整える
        seg = saturate(seg * 0.92, 1.35) * ((46.0 / f1) ** 0.30)
        lv = (
            0.78 if (b < FLOWA or b >= OGROOVE)
            else 0.65 if b in BUILDS
            else 1.0
        )
        add(x, fade(seg, 0.005, 0.008), b * BAR, lv)

    x *= gap()[:, 0]
    x = hp(lp(x, 140.0, order=3), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.94, release=0.55, curve=1.5)
    level = automate([(0, 1.0), (136, 1.0), (140, 0.35), (144, 0.0), (BARS + TAIL, 0.0)])
    return stereo(x * level)


def reese() -> np.ndarray:
    """温かくうねる Liquid Funk リースベース（中低域 115〜900 Hz）。
    サブ帯域を綺麗に避けつつ、左右の微細なデチューンとうねりで深みを出す。"""
    out = np.zeros((N, 2))
    for b in range(BARS):
        if b not in ALL_BEATS:
            continue
        c = CHORDS[b % 8]
        f1, f2 = midi_hz(c.bass), midi_hz(c.bass2)
        freqs = np.full(BAR, f1)
        if f1 != f2:
            mid_i = 2 * BEAT
            glide = int(0.08 * SR)
            freqs[mid_i : mid_i + glide] = np.geomspace(f1, f2, glide)
            freqs[mid_i + glide :] = f2

        # わずかにデチューンしたノコギリ波 2 組（左右で位相を少しずつずらす）
        l_sig = (saw(freqs * 0.996, BAR, 0.0) + saw(freqs * 1.004, BAR, 0.23) + saw(freqs * 2.002, BAR, 0.5) * 0.25)
        r_sig = (saw(freqs * 0.995, BAR, 0.37) + saw(freqs * 1.005, BAR, 0.71) + saw(freqs * 1.998, BAR, 0.1) * 0.25)
        seg = np.stack([l_sig, r_sig], axis=1) * 0.4

        # ドロップ・ローラーでは 8 分の躍動感あるエンベロープうねりを足す
        if b in FULL_GROOVE:
            t_bar = np.arange(BAR) / BAR
            pulse = 0.80 + 0.20 * np.sin(2.0 * np.pi * (2.0 * t_bar if b < DROP2 else 4.0 * t_bar))
            seg *= pulse[:, None]
        # コードごとの音程差で特定小節（Bb2 など）だけピークが突出しないよう均一化
        rms = float(np.sqrt((seg**2).mean())) + 1e-9
        seg = seg / rms * 0.28
        lv = 0.62 if (b < FLOWA or b >= OGROOVE) else 1.0
        add(out, fade(seg, 0.008, 0.012), b * BAR, lv)

    out *= gap()
    lfo = 1.0 + 0.18 * np.sin(2.0 * np.pi * np.arange(N) / (4 * BAR))
    cutoff = automate([
        (0, 320), (8, 360), (24, 520), (32, 420), (48, 820),
        (64, 880), (72, 650), (88, 900), (104, 960), (112, 700),
        (120, 480), (136, 320), (BARS + TAIL, 300),
    ], log=True) * lfo
    out = svf(out, cutoff, q=1.0, poles=4)
    out = saturate(hp(out, 85.0), 1.45)
    # 280 Hz 以下は完全モノラルにして低域の芯を締め、広さも整える
    low = lp(out, 280.0)
    out = out - low + stereo(mono(low))
    out = out * sidechain(0.76, 0.52)
    return soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ 上モノ・ハーモニー


def chords() -> np.ndarray:
    """空へ抜けるような広がりのスーパーソウ・リキッドコード。ドロップでサイドチェインで躍動する。"""
    rng = np.random.default_rng(205)
    n = BAR + int(0.18 * SR)
    env = adsr(n, BAR - int(0.015 * SR), 0.014, 0.4, 0.86, 0.06)[:, None]
    segments = []
    for c in CHORDS:
        seg = np.zeros((n, 2))
        for i, m in enumerate(c.pad + c.top):
            f = midi_hz(m)
            x = supersaw(f, n, rng, 20.0, 1.0) * 0.42
            x[:, 0] += supersaw(f, n, rng, 25.0, 0.0)[:, 0] * 0.85
            x[:, 1] += supersaw(f, n, rng, 17.0, 0.0)[:, 1] * 0.85
            seg += x * env * (0.95 if i < len(c.pad) else 0.58)
        segments.append(seg)

    out = place(segments, bars((BUILD1, ROLLER), (BUILD2, OGROOVE)))
    out *= gap()
    cutoff = automate([
        (0, 400), (40, 450), (47.5, 5500), (48, 10500), (64, 10500),
        (64.01, 450), (80, 450), (87.5, 6500), (88, 11500), (104, 13000),
        (112, 9500), (120, 1600), (120.5, 450), (BARS + TAIL, 450),
    ], log=True)
    level = automate([
        (0, 0.0), (39.9, 0.0), (40, 0.25), (47.5, 0.88), (48, 1.0), (64, 1.0), (64.2, 0.0),
        (79.9, 0.0), (80, 0.28), (87.5, 0.92), (88, 1.0), (104, 1.0), (112, 0.85),
        (119.5, 0.55), (120.2, 0.0), (BARS + TAIL, 0.0),
    ])
    out = svf(out, cutoff, q=0.85, poles=4) * level[:, None]
    out = hp(out, 210.0)
    out = out * sidechain(0.75, 0.55)
    out = soft_clip(out, 0.60 * max(float(np.abs(out).max()), 1e-6))
    wet = reverb(out, rt60=2.2, predelay=0.02, bright=0.52, lowcut=380.0, seed=21)
    out = shelf(out + wet * db(-12.5), 10500.0, 2.5)
    return soft_clip(out, 0.62 * max(float(np.abs(out).max()), 1e-6))


def _lead_voice(freq: float, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    """透明感と抜けのある Liquid リード音色。リリースを短めに切り、16 分の輪郭を立てる。"""
    n = gate_n + int(0.11 * SR)
    t = np.arange(n) / SR
    x = supersaw(freq, n, rng, 13.0, 0.7) * 0.72
    x += stereo(square(freq, n, rng.random(), pw=0.35)) * 0.22
    # わずかなガラス質 FM アタック（15 ms だけキラッと光る）
    fm = np.sin(2 * np.pi * freq * t + 1.4 * np.exp(-t / 0.02) * np.sin(2 * np.pi * freq * 3.0 * t))
    x += stereo(fm) * 0.18
    x = svf(x, 3800.0 + 6200.0 * np.exp(-t / 0.11), q=0.85)
    return x * adsr(n, gate_n, 0.003, 0.10, 0.68, 0.032)[:, None]


def _render_melody(notes: list[tuple[int, int, int, int]], transpose: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    segs = [np.zeros((BAR + int(0.35 * SR), 2)) for _ in range(8)]
    for b, pos, length, m in notes:
        gate_n = int(length * S16 * 0.82)
        add(segs[b], _lead_voice(midi_hz(m + transpose), gate_n, rng), pos * S16)
    return segs


def lead() -> np.ndarray:
    """エモーショナルに疾走するリードメロディ。ドロップ 2 クライマックスではオクターブ上を重ねる。"""
    main_segs = _render_melody(MELODY_MAIN, 0, seed=301)
    climax_segs = _render_melody(MELODY_CLIMAX, 0, seed=302)
    climax_oct = _render_melody(MELODY_CLIMAX, 12, seed=303)

    out = place(main_segs, bars((BUILD1 + 4, ROLLER), (BUILD2 + 4, CLIMAX)))
    out += place(climax_segs, bars((CLIMAX, DOUT)))
    out += place(climax_oct, bars((CLIMAX, DOUT))) * 0.25

    cutoff = automate([
        (0, 700), (44, 900), (47.5, 4200), (48, 12500), (64, 12500),
        (84, 950), (87.5, 4800), (88, 13000), (104, 14500), (112, 12000), (BARS + TAIL, 12000),
    ], log=True)
    level = automate([
        (0, 0.0), (43.9, 0.0), (44, 0.32), (47.5, 0.72), (48, 1.0), (64, 1.0), (64.1, 0.0),
        (83.9, 0.0), (84, 0.36), (87.5, 0.78), (88, 1.0), (112, 1.0), (112.1, 0.0), (BARS + TAIL, 0.0),
    ])
    out = svf(out, cutoff, q=0.8) * level[:, None]
    out *= gap()
    out = hp(out, 280.0)
    out = out * sidechain(0.35, 0.45)
    # 付点 8 分のピンポンディレイと短めの残響で輪郭を保ったまま空間に広げる
    out = out + delay(out, 3 * S16 / SR, 0.34, 4200.0, repeats=6) * db(-12.5)
    wet = reverb(out, rt60=1.6, predelay=0.025, bright=0.5, lowcut=480.0, seed=22)
    out = shelf(out + wet * db(-12.5), 9000.0, 1.5)
    return soft_clip(out, 0.48 * max(float(np.abs(out).max()), 1e-6))


def fm_piano() -> np.ndarray:
    """Liquid Funk の心臓部: VCSL FM Piano（c4=60）によるジャジーで躍動的なコードカッティング。"""
    # 16 分の軽快なコンピング・リズム (16 分位置, 16 分での長さ, ベロシティ)
    comp_a = [(0, 2, 0.95), (3, 1, 0.68), (6, 2, 0.84), (10, 2, 0.88), (14, 1, 0.70)]
    comp_b = [(0, 2, 0.92), (4, 1, 0.62), (6, 2, 0.86), (11, 2, 0.82), (14, 2, 0.76)]
    sparse_comp = [(0, 3, 0.85), (6, 2, 0.65), (12, 2, 0.72)]

    def make_bar(c: Chord, pattern: list[tuple[int, int, float]]) -> np.ndarray:
        seg = np.zeros((BAR + int(0.35 * SR), 2))
        for pos, dur, vel in pattern:
            length = int(dur * S16 * 1.15) + int(0.08 * SR)
            for i, m in enumerate(c.pad):
                x = sampled(VCSL_FM, m, match="vl2", c4=60)[:length]
                x = fade(x, 0.001, 0.06)
                p = -0.35 + 0.70 * (i / max(1, len(c.pad) - 1))
                add(seg, pan(mono(x), p), pos * S16 + i * int(0.004 * SR), vel * (0.9 if i > 0 else 1.0))
        return seg

    segs_full = [make_bar(c, comp_a if i % 2 == 0 else comp_b) for i, c in enumerate(CHORDS)]
    segs_sparse = [make_bar(c, sparse_comp) for c in CHORDS]

    out = place(segs_sparse, bars((IGROOVE + 8, FLOWA), (OGROOVE, OGROOVE + 8))) * 0.65
    out += place(segs_full, bars((FLOWA, BREAK1), (DROP1, BREAK2), (DROP2, OGROOVE)))
    out *= gap()
    out = hp(out, 200.0)
    out = out * sidechain(0.42, 0.45)
    out = soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))
    out = out + delay(out, 3 * S16 / SR, 0.28, 3600.0, repeats=5) * db(-14.0)
    wet = reverb(out, rt60=1.7, predelay=0.02, bright=0.5, lowcut=380.0, seed=23)
    return out + wet * db(-12.5)


PIANO_KEYS = [22, 25, 28, 31, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81,
              84, 87, 90, 92, 95, 98, 101, 104, 107]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _piano_note(m: int, vel: float, length: int) -> np.ndarray:
    key = min(PIANO_KEYS, key=lambda k: abs(k - m))
    octave = key // 12 - 2  # Live の表記は C3 = 60
    name = NOTE_NAMES[key % 12] + (f" {-octave}" if octave < 0 else str(octave))
    x = load(f"Multisamples/Grand Piano/GrandPiano {name} mf.aif")
    x = repitch(x, m - key)[:length]
    return fade(x, 0.0, 0.16) * vel


def piano() -> np.ndarray:
    """ブレイクダウンとエンディングを彩るエモーショナルなグランドピアノ。"""
    out = np.zeros((N, 2))

    def chord_bar(bar: int, soft: float = 1.0) -> None:
        c = CHORDS[bar % 8]
        for pos, vel in ((0, 1.0), (6, 0.72), (10, 0.78), (14, 0.62)):
            start = bar * BAR + pos * S16
            ring = min(int(0.85 * BAR), (bar + 1) * BAR - start + int(0.15 * BAR))
            notes = ([c.bass, c.bass + 12] + list(c.pad)) if pos == 0 else list(c.pad[1:])
            for i, m in enumerate(notes):
                add(out, _piano_note(m, vel * soft * (0.85 if i > 1 else 1.0), ring),
                    start + i * int(0.008 * SR))

    for b in bars((BREAK1, BUILD1), (BREAK2, BUILD2)):
        chord_bar(b, 1.0)
    for b in bars((BUILD1, BUILD1 + 4), (BUILD2, BUILD2 + 4)):
        chord_bar(b, 0.9 - 0.18 * (b % 4))
    # 最後は静かな Fm9 を余韻いっぱいに鳴らして終わる
    for i, m in enumerate([41, 48, 53, 56, 60, 63, 67, 72]):
        add(out, _piano_note(m, 0.88, int(3.6 * BAR)), BARS * BAR + i * int(0.018 * SR))

    out = hp(out, 85.0)
    wet = reverb(out, rt60=2.8, predelay=0.025, bright=0.45, lowcut=320.0, seed=24)
    return shelf(out + wet * db(-11.5), 6500.0, 1.2)


def harp() -> np.ndarray:
    """VCSL Concert Harp（c4=60）による、水面できらめくような 16 分の液体アルペジオ。"""
    arp_idx = [0, 2, 1, 3, 4, 2, 3, 5, 4, 3, 2, 4, 5, 3, 2, 1]
    sparse_pts = [(0, 0), (3, 2), (6, 4), (10, 3), (14, 5)]

    def harp_note(m: int, length: int, vel: float, p: float) -> np.ndarray:
        x = sampled(VCSL_HARP, m, match="mf1", c4=60)[:length]
        return pan(mono(fade(x, 0.001, 0.045)), p) * vel

    full_segs = []
    sparse_segs = []
    for c in CHORDS:
        seg_f = np.zeros((BAR + int(0.25 * SR), 2))
        for pos, idx in enumerate(arp_idx):
            vel = 0.95 if pos in (0, 4, 8, 12) else 0.58 if pos % 2 == 0 else 0.42
            p = -0.55 + 1.10 * (idx / 5.0)
            add(seg_f, harp_note(c.arp[idx], int(0.18 * SR), vel, p), pos * S16)
        full_segs.append(seg_f)

        seg_s = np.zeros((BAR + int(0.45 * SR), 2))
        for pos, idx in sparse_pts:
            p = -0.45 + 0.90 * (idx / 5.0)
            add(seg_s, harp_note(c.arp[idx], int(0.35 * SR), 0.85, p), pos * S16)
        sparse_segs.append(seg_s)

    out = place(sparse_segs, bars((INTRO, IGROOVE), (BREAK1, BUILD1), (BREAK2, BUILD2), (OUTRO, BARS)))
    out += place(full_segs, bars((FLOWA, BREAK1), (BUILD1 + 4, ROLLER + 8), (BUILD2 + 4, OGROOVE)))

    # セクションの境目に駆け上がるハープのグリッサンド
    scale_fm = [65, 67, 68, 70, 72, 73, 75, 77, 79, 80, 82, 84, 87, 89]
    for target_bar in (FLOWA, BREAK1, DROP1, BREAK2, DROP2, CLIMAX):
        start = target_bar * BAR - int(0.42 * BAR)
        step = int(0.42 * BAR / len(scale_fm))
        for k, m in enumerate(scale_fm):
            p = -0.6 + 1.2 * (k / (len(scale_fm) - 1))
            add(out, harp_note(m, int(0.32 * SR), 0.45 + 0.45 * k / len(scale_fm), p), start + k * step)

    out *= gap()
    out = hp(out, 280.0)
    out = out * sidechain(0.30, 0.40)
    out = soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))
    out = out + delay(out, 3 * S16 / SR, 0.35, 4500.0, repeats=6) * db(-11.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.55, lowcut=450.0, seed=25)
    return out + wet * db(-11.5)


def micro_arp() -> np.ndarray:
    """エレクトロニカ的な緻密さを加える、ステレオ定位の 16 分マイクロプラック。"""
    rng = np.random.default_rng(401)
    pat = [0, 3, 2, 5, 1, 4, 2, 5, 3, 1, 4, 2, 5, 4, 3, 1]
    accents = {0, 3, 6, 8, 11, 14}

    def mpluck(freq: float, vel: float, pos_pan: float) -> np.ndarray:
        n = int(0.14 * SR)
        t = np.arange(n) / SR
        x = saw(freq, n) * 0.55 + square(freq * 2.0, n, 0.25, pw=0.3) * 0.28 + sine(freq * 3.0, n) * 0.15
        x = svf(x, 420.0 + 4800.0 * vel * np.exp(-t / 0.028), q=2.0, poles=4)
        x *= np.minimum(1.0, t / 0.0015) * np.exp(-t / 0.042) * vel
        return pan(x, pos_pan)

    segs = []
    for c in CHORDS:
        seg = np.zeros((BAR + int(0.16 * SR), 2))
        for i in range(16):
            idx = pat[i]
            m = c.arp[idx]
            vel = 1.0 if i in accents else 0.46
            p = rng.uniform(-0.75, 0.75)
            add(seg, mpluck(midi_hz(m), vel, p), i * S16)
        segs.append(seg)

    out = place(segs, bars((FLOWA, BREAK1), (BREAK1 + 4, BUILD1), (DROP1, BREAK2), (DROP2, OGROOVE)))
    out *= gap()
    cutoff = automate([
        (0, 1200), (24, 3200), (32, 6000), (36, 1800), (40, 4000),
        (48, 8500), (64, 9500), (72, 4500), (88, 9500), (104, 11500),
        (120, 3500), (BARS + TAIL, 2000),
    ], log=True)
    out = svf(out, cutoff, q=0.9)
    out = hp(out, 380.0)
    out = out * sidechain(0.45, 0.42)
    out = soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))
    out = out + delay(out, 3 * S16 / SR, 0.38, 4200.0, repeats=6) * db(-10.5)
    wet = reverb(out, rt60=1.6, predelay=0.018, bright=0.55, lowcut=550.0, seed=26)
    return out + wet * db(-12.5)


def vibes() -> np.ndarray:
    """VCSL Vibraphone Soft Mallets（c4=72、MIDI 60 以上使用）。
    水中の泡のように透き通った対旋律とブレイクダウンのモチーフを奏でる。"""

    def render_vibe(notes: list[tuple[int, int, int, int]], decay_s: float) -> list[np.ndarray]:
        segs = [np.zeros((BAR + int(0.9 * SR), 2)) for _ in range(8)]
        for k, (b, pos, length, m) in enumerate(notes):
            dur = int(min(decay_s, length * S16 / SR + 0.28) * SR)
            x = sampled(VCSL_VIBE_SOFT, m, match="v2", c4=72)[:dur]
            x = fade(x, 0.001, min(0.18, dur / SR * 0.5))
            p = -0.32 if k % 2 == 0 else 0.32
            add(segs[b], pan(mono(x), p), pos * S16)
        return segs

    break_segs = render_vibe(VIBES_BREAK, 0.55)
    counter_segs = render_vibe(VIBES_COUNTER, 0.38)

    out = place(break_segs, bars((BREAK1, BUILD1), (BREAK2, BUILD2)))
    out += place(counter_segs, bars((FLOWA, BREAK1), (DROP1 + 8, ROLLER), (CLIMAX, DOUT)))
    out *= gap()
    out = hp(out, 320.0)
    out = out + delay(out, 3 * S16 / SR, 0.42, 4600.0, repeats=6) * db(-9.5)
    wet = reverb(out, rt60=2.6, predelay=0.028, bright=0.52, lowcut=450.0, seed=27)
    return out + wet * db(-10.0)


def shimmer_pad() -> np.ndarray:
    """海の中／高高度の空の無重力感を作るアトモスフェリック・パッド。
    アナログ風ステレオパッドに VCSL Bowed Vibraphone（c4=72）のオクターブ上の煌めきを重ねる。"""
    rng = np.random.default_rng(501)
    n = BAR + int(1.0 * SR)
    env = adsr(n, BAR, 0.35, 0.8, 0.9, 0.45)

    def pad_bar(c: Chord, add_shimmer: bool) -> np.ndarray:
        seg = np.zeros((n, 2))
        for m in c.pad[:4]:
            f = midi_hz(m)
            x = pan(saw(f * 1.0035, n, rng.random()), -0.82) + pan(saw(f * 0.9965, n, rng.random()), 0.82)
            seg += (x + stereo(sine(f, n)) * 0.45) * env[:, None]
        if add_shimmer:
            # Bowed Vibraphone で透明感のある高次ハーモニクスを重ねる（音程: 5th と 9th/Root）
            for idx, m in enumerate((c.top[0], c.top[-1])):
                bw = sampled(VCSL_VIBE_BOW, m, c4=72)[:n]
                bw = fade(bw, 0.25, 0.35)
                seg += pan(mono(bw), -0.65 if idx == 0 else 0.65) * 0.34
        return seg

    segs_warm = [pad_bar(c, add_shimmer=False) for c in CHORDS]
    segs_shim = [pad_bar(c, add_shimmer=True) for c in CHORDS]

    out = place(segs_warm, bars((INTRO, FLOWA), (DROP1, ROLLER), (DROP2, OGROOVE), (OUTRO, BARS)))
    out += place(segs_shim, bars((FLOWA, BUILD1 + 4), (ROLLER, BUILD2 + 4), (CLIMAX, DOUT)))
    # 最後の余韻に Fm9 の Bowed Shimmer を長く残す
    end_n = 3 * BAR
    end_seg = np.zeros((end_n, 2))
    end_env = adsr(end_n, int(1.6 * BAR), 0.3, 1.0, 0.85, 1.4)[:, None]
    for m in CHORDS[0].pad[:4]:
        f = midi_hz(m)
        end_seg += (pan(saw(f * 1.003, end_n, rng.random()), -0.8) + pan(saw(f * 0.997, end_n, rng.random()), 0.8)) * end_env
    for m in (72, 79):
        end_seg += fade(sampled(VCSL_VIBE_BOW, m, c4=72)[:end_n], 0.35, 1.2) * 0.35
    add(out, end_seg, BARS * BAR)

    lfo = 1.0 + 0.24 * np.sin(2.0 * np.pi * np.arange(N) / (8 * BAR))
    cutoff = automate([
        (0, 750), (8, 1400), (24, 1800), (32, 2400), (44, 3200), (48, 1600),
        (64, 2000), (72, 2600), (84, 3400), (88, 1700), (104, 2400),
        (120, 1500), (136, 1100), (BARS + TAIL, 650),
    ], log=True) * lfo
    level = automate([
        (0, 0.85), (8, 0.55), (24, 0.72), (32, 1.0), (44, 0.85), (47.5, 0.0),
        (48, 0.48), (64, 0.65), (72, 1.0), (84, 0.85), (87.5, 0.0),
        (88, 0.52), (104, 0.68), (120, 0.50), (136, 0.75), (144, 0.85), (BARS + TAIL, 0.75),
    ])
    out = svf(out, cutoff, q=0.8, poles=4) * level[:, None]
    out = hp(out, 200.0)
    low = lp(out, 320.0)
    out = out - low + stereo(mono(low))
    out = out * sidechain(0.45, 0.55)
    wet = reverb(out, rt60=4.2, predelay=0.03, bright=0.45, lowcut=320.0, seed=28)
    return out * db(-2.0) + wet * db(-5.5)


# ================================================================ FX


def fx() -> np.ndarray:
    """波と風のようなライザー／ダウンリフター、リバースシンバル、クラッシュ、ブレイク頭のサブドロップ。"""
    crash = hp(load(f"{DNB_ESS}/Drum Hits/D_B Cymbal 01.wav"), 450.0)
    sub_drop = fade(load(f"{DNB_ESS}/FX/Sub Drop.wav")[: int(2.4 * SR)], 0.002, 0.4)
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tonal: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 260.0 * (42.0**p), q=2.4, mode="bp") * 1.8
        x += svf(noise(n, seed + 1), 500.0 * (24.0**p), q=0.8, mode="hp") * 0.22 * p[:, None]
        if tonal:
            f = 174.61 * (4.0**p)  # F3 → F5 へ上昇
            x += stereo(svf(saw(f, n) + saw(f * 1.008, n, 0.4), 700.0 + 4800.0 * p, q=1.0)) * 0.26
            trem = 0.65 + 0.35 * np.sin(2 * np.pi * np.arange(n) / (S16 * 2))
            x *= (1.0 - p * 0.45 + p * 0.45 * trem)[:, None]
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0.0, 0.012), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 8500.0 * (0.03**p), q=1.6, mode="lp")
        x *= ((1.0 - p) ** 2.6)[:, None] * level
        add(out, fade(x, 0.005, 0.0), start_bar * BAR)

    up(IGROOVE, 2, 0.45, 610, False)
    up(FLOWA, 2, 0.50, 612, False)
    up(BREAK1, 2, 0.55, 614, False)
    up(DROP1 - 0.5, 7.5, 0.95, 616, True)
    up(ROLLER, 1, 0.40, 618, False)
    up(BREAK2, 2, 0.55, 620, False)
    up(DROP2 - 0.5, 7.5, 1.0, 622, True)
    up(CLIMAX, 2, 0.60, 624, False)
    up(OGROOVE, 2, 0.45, 626, False)

    for b, lv, seed in ((BREAK1, 0.55, 630), (DROP1, 0.80, 632), (BREAK2, 0.55, 634),
                        (DROP2, 0.85, 636), (CLIMAX, 0.65, 638), (OUTRO, 0.50, 640)):
        down(b, 4, lv, seed)

    # クラッシュとリバースシンバル
    for b, lv in ((IGROOVE, 0.5), (FLOWA, 0.5), (DROP1, 0.9), (DROP1 + 8, 0.55),
                  (DROP2, 0.95), (CLIMAX, 0.75), (DOUT, 0.55)):
        add(out, crash, b * BAR, lv * 0.52)

    rev_n = 2 * BAR
    rev_src = np.zeros((rev_n, 2))
    add(rev_src, crash, 0)
    rev_src = rev_src + reverb(rev_src, rt60=2.2, bright=0.6, lowcut=500.0, seed=650)
    rev = fade(rev_src[::-1], 0.25, 0.004) * 0.36
    for b in (IGROOVE, FLOWA, BREAK1, DROP1, BREAK2, DROP2, CLIMAX, OGROOVE):
        add(out, rev, b * BAR - rev_n)

    # ブレイクとエンドの頭だけ穏やかなサブドロップ
    for b, lv in ((BREAK1, 0.45), (BREAK2, 0.48), (BARS, 0.50)):
        add(out, sub_drop, b * BAR, lv)

    wet = reverb(hp(out, 240.0), rt60=2.4, predelay=0.02, bright=0.55, lowcut=420.0, seed=29)
    return out + wet * db(-10.0)


# ================================================================ ミックス

REF_DROP = (DROP1, ROLLER)
REF_BREAK = (BREAK1, BUILD1)

TRACKS = [
    Part("Kick", kick, -15.5, REF_DROP, 14, 4),
    Part("Snare", snare, -27.5, REF_DROP, 15, 4),
    Part("LiqBreak", liquid_break, -21.0, REF_DROP, 16, 4),
    Part("JngBreak", jungle_break, -26.0, REF_DROP, 28, 4),
    Part("Hats", hats, -25.0, REF_DROP, 17, 4),
    Part("RideGltc", ride_glitch, -26.0, (CLIMAX, DOUT), 13, 4),
    Part("Fills", fills, -24.5, (BUILD1, DROP1), 29, 8),
    Part("Sub", sub, -17.5, REF_DROP, 9, 8),
    Part("Reese", reese, -19.5, REF_DROP, 22, 8),
    Part("Chords", chords, -18.5, REF_DROP, 24, 8),
    Part("Lead", lead, -19.5, REF_DROP, 12, 8),
    Part("FMPiano", fm_piano, -23.0, REF_DROP, 18, 8),
    Part("Piano", piano, -20.5, REF_BREAK, 19, 8),
    Part("Harp", harp, -24.5, REF_DROP, 21, 8),
    Part("MicroArp", micro_arp, -24.5, REF_DROP, 20, 8),
    Part("Vibes", vibes, -24.0, (BREAK2, BUILD2), 26, 8),
    Part("ShimPad", shimmer_pad, -26.0, REF_BREAK, 25, 8),
    Part("FX", fx, -26.5, (BUILD1, DROP1), 41, 8),
]
