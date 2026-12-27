"""「Thermocline」: 170 BPM / E マイナーの Liquid Funk（Jungle / DnB / Electronica）。

水温躍層（Thermocline）— 陽光の差す浅瀬の静けさから、深くて透明な海流へ滑り込むような
Liquid Funk。冒頭 32 小節（約 45 秒）はサブベースを温存して空気感づくりに全振りし、
ドロップではハープの 16 分アルペジオ・エレクトロニカ系マイクロプラック（MicroArp）・
FM ピアノ・広がりのあるコードを重ねて、Pelagic Drift 譲りの厚みと疾走爽快感を出す。

- コード進行（8 小節 1 周、E マイナー / G メジャー平行調）:
  Cmaj9/E → D6/9/F# → Gmaj9 → Am9(→Bm7/F#) | Cmaj9/E → Dadd9/F# → Em9 → Am9(→B7sus4/F#)
  サブベースは E1〜A1（41.2〜55.0 Hz、中央 F#1）。
- 主旋律は 16 分 1 個ぶんの短い音を中心に、ポルタメントやビブラートを使わずキレよく刻む。
  小節ごとにリズム配置（表拍駆動・付点の間・16 分の細かな波）を変化させ、
  上行跳躍を連続させず下降カスケードと穏やかなアーチを組み合わせて自然な流れを作る。
- リズムは 170 BPM 原速のクリーンなブレイク、要所のジャングルチョップ、ウッディなリム＆コンガ、
  +5 ms レイドバックのゴーストスネア、2 発目のキックに連動して転がるサブベースで構成。
  ボーカルチョップなし。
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
    widen,
)

TITLE = "Thermocline"
GRID = Grid(170, bars=152, tail=4)
LIMITER = (5.9, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (32, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ 1

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節
SURFACE = 0      # 0–8:   無重力イントロ（ベース・ドラムなし）
CURRENT = 8      # 8–16:  微細パーカッションと FM ピアノの脈動（まだベースなし）
SUBMERGE = 16    # 16–24: ローパスされた心拍キック＋ピアノ＋ビブラフォン＆薄い MicroArp（サブはまだなし）
ASCENT1 = 24     # 24–32: フィルターが開くブレイクとビルド
DROP1 = 32       # 32–48: ドロップ 1（サブベース初解禁＋ハープ／MicroArp／コード全開）
DRIFT = 48       # 48–56: リードを抜いたディープ・リキッド・グルーヴ
BREAK2 = 56      # 56–64: 没入ブレイクダウン（ピアノ＋シマー＋チャイム）
ASCENT2 = 64     # 64–72: ビルド 2
DROP2 = 72       # 72–88: ドロップ 2
CLIMAX = 88      # 88–96: クライマックス（オクターブ層＋ジャングルチョップ）
GLIDE = 96       # 96–104: 滑空（リードが抜けてアルペジオと和音が伸びる）
REPRISE = 104    # 104–120: ラスト・ラン（前半 8 小節でピアノ＋リードの回帰、後半 8 小節で着地）
OGROOVE = 120    # 120–136: DJ 用アウトロ・グルーヴ
DISSOLVE = 136   # 136–152: サブとキックが抜け、最初の無重力空間へ溶けていく

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Surface", SURFACE, 8),
    ("Current", CURRENT, 8),
    ("Submerge", SUBMERGE, 8),
    ("Ascent 1", ASCENT1, 8),
    ("Drop 1", DROP1, 16),
    ("Drift", DRIFT, 8),
    ("Deep Break", BREAK2, 8),
    ("Ascent 2", ASCENT2, 8),
    ("Drop 2", DROP2, 16),
    ("Climax", CLIMAX, 8),
    ("Glide", GLIDE, 8),
    ("Reprise", REPRISE, 16),
    ("Outro Groove", OGROOVE, 16),
    ("Dissolve", DISSOLVE, 16),
    ("End", BARS, TAIL),
]

DROPS = set(bars((DROP1, DRIFT), (DROP2, GLIDE), (REPRISE, OGROOVE)))
FULL_SUB = set(bars((DROP1, BREAK2), (DROP2, DISSOLVE)))  # 32 小節以降、ブレイク 2 と終盤を除いてサブが鳴る
CLIMAX_BARS = set(bars((DROP1 + 8, DRIFT), (DROP2 + 8, GLIDE), (REPRISE, REPRISE + 8)))
BUILDS = set(bars((ASCENT1, DROP1), (ASCENT2, DROP2)))

# リズム隊が黙る「抜き」: {小節: 黙り始める 16 分位置}
HOLES = {
    ASCENT1 + 7: 8,
    DROP1 + 7: 12,
    DROP1 + 15: 12,
    DRIFT + 7: 12,
    ASCENT2 + 7: 8,
    DROP2 + 7: 12,
    DROP2 + 15: 12,
    CLIMAX + 7: 12,
    REPRISE + 7: 12,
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
    """音名（"e4"、"f#5"、"bb4"）を MIDI ノートにする。c4 = 60。"""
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
    sub: int          # 前半のサブベース MIDI (E1=28 .. A1=33)
    sub2: int         # 後半（3〜4拍目）のサブベース MIDI
    bass: int         # 温かな低中域ベース MIDI
    bass2: int
    pad: list[int]    # 透明感のある 9th / maj7 / 6-9 ボイシング（5音）
    top: list[int]    # ドロップ時の広がりコード上層（3音）
    arp: list[int]    # ハープ・MicroArp 用（6音）


# 8 小節のコード進行（E マイナー / G メジャー平行調）:
# Cmaj9/E → D6/9/F# → Gmaj9 → Am9(→Bm7/F#) | Cmaj9/E → Dadd9/F# → Em9 → Am9(→B7sus4/F#)
CHORDS = [
    Chord(28, 28, 40, 40, [52, 59, 60, 62, 67], [71, 74, 79], [64, 67, 71, 74, 78, 79]),
    Chord(30, 30, 42, 42, [54, 57, 59, 62, 64], [74, 76, 78], [66, 69, 71, 74, 76, 78]),
    Chord(31, 31, 43, 43, [55, 59, 62, 66, 69], [74, 78, 81], [67, 71, 74, 78, 81, 83]),
    Chord(33, 30, 45, 42, [57, 60, 64, 67, 71], [72, 76, 79], [64, 67, 71, 72, 76, 79]),
    Chord(28, 28, 40, 40, [52, 59, 60, 62, 67], [71, 74, 79], [64, 67, 71, 74, 78, 79]),
    Chord(30, 30, 42, 42, [54, 57, 62, 64, 69], [74, 78, 81], [66, 69, 74, 76, 78, 81]),
    Chord(28, 28, 40, 40, [52, 55, 59, 62, 66], [71, 76, 78], [64, 67, 71, 74, 76, 78]),
    Chord(33, 30, 45, 42, [57, 60, 64, 66, 71], [71, 76, 78], [64, 66, 69, 71, 76, 78]),
]

# メインメロディ（8 小節）:
# 16 分 1 個ぶんの短く歯切れのよい音を軸に、小節ごとにリズムを変化させる。
# 上行跳躍を連続させず、穏やかなアーチ（Bar 0/4）・付点の間（Bar 1/5）・下降カスケード（Bar 2/3/6/7）を織り交ぜる。
MELODY_MAIN = seq(
    "b4  .  d5  .  | e5  .  d5  b4 | g4  .  .   .  | b4  .  a4  .  ",
    "f#4 .  .   a4 | d5  .  .   b4 | a4  .  f#4 e4 | f#4 .  .   .  ",
    "g5  .  f#5 .  | d5  .  b4  .  | d5  e5 f#5 .  | d5  .  .   .  ",
    "e5  .  d5  c5 | b4  .  a4  .  | g4  .  .   .  | .   .  .   .  ",
    "b4  .  c5  .  | d5  .  g5  f#5| e5  .  d5  .  | b4  .  .   .  ",
    "a4  .  .   b4 | d5  .  e5  .  | f#5 .  d5  b4 | a4  .  .   .  ",
    "g5  .  f#5 e5 | d5  .  b4  .  | e5  .  d5  b4 | g4  .  .   .  ",
    "c5  .  b4  .  | a4  .  g4  f#4| b4  .  .   .  | .   .  .   .  ",
)

# クライマックス用: 後半 4 小節で高音域から爽快に降りるカスケード（上行の繰り返しを避ける）
MELODY_CLIMAX = seq(
    "b4  .  d5  .  | e5  .  d5  b4 | g4  .  .   .  | b4  .  a4  .  ",
    "f#4 .  .   a4 | d5  .  .   b4 | a4  .  f#4 e4 | f#4 .  .   .  ",
    "g5  .  f#5 .  | d5  .  b4  .  | d5  e5 f#5 .  | d5  .  .   .  ",
    "e5  .  d5  c5 | b4  .  a4  .  | g4  .  .   .  | .   .  .   .  ",
    "g5  .  f#5 .  | e5  .  d5  b4 | e5  .  d5  .  | b4  .  .   .  ",
    "a5  .  .   f#5| d5  .  e5  .  | f#5 .  e5  d5 | a4  .  .   .  ",
    "b5  .  a5  g5 | f#5 .  e5  .  | g5  .  f#5 d5 | b4  .  .   .  ",
    "e5  .  d5  c5 | b4  .  a4  f#4| b4  .  .   .  | .   .  .   .  ",
)

# ビブラフォンの繊細な対旋律（フレーズ終わりの空間で軽やかに応える）
VIBES_COUNTER = seq(
    ".   .  .   .  | .   .  .   .  | .   .  d5  .  | .   .  .   .  ",
    ".   .  .   .  | .   .  .   .  | .   .  .   .  | a5  .  f#5 d5 ",
    ".   .  .   .  | .   .  .   .  | .   .  .   .  | g5  .  a5  b5 ",
    ".   .  .   .  | .   .  .   .  | .   .  e5  .  | g5  .  f#5 d5 ",
    ".   .  .   .  | .   .  .   .  | .   .  .   .  | g5  .  f#5 d5 ",
    ".   .  .   .  | .   .  .   .  | .   .  .   .  | d6  .  a5  f#5",
    ".   .  .   .  | .   .  .   .  | .   .  .   .  | b5  .  g5  e5 ",
    ".   .  .   .  | .   .  .   .  | .   .  f#5 .  | a5  .  .   .  ",
)

# Submerge / Deep Break 用の親密なビブラフォンモチーフ
VIBES_INTIMATE = seq(
    "b4  .  d5  .  | e5  .  .   .  | d5  .  b4  .  | .   .  .   .  ",
    "f#4 .  .   a4 | d5  .  .   .  | a4  .  f#4 .  | .   .  .   .  ",
    "g5  .  f#5 .  | d5  .  b4  .  | d5  .  f#5 .  | .   .  .   .  ",
    "e5  .  d5  .  | c5  .  b4  .  | a4  .  .   .  | .   .  .   .  ",
    "b4  .  c5  .  | d5  .  g5  .  | f#5 .  e5  .  | .   .  .   .  ",
    "a4  .  .   b4 | d5  .  e5  .  | f#5 .  d5  .  | .   .  .   .  ",
    "g5  .  f#5 .  | d5  .  b4  .  | e5  .  b4  .  | .   .  .   .  ",
    "c5  .  b4  .  | a4  .  f#4 .  | b4  .  .   .  | .   .  .   .  ",
)

# ================================================================ 素材パス

DNB170 = "packs/musicradar-dnb-170/musicradar-drumnbass-170bpm"
DNB175 = "packs/musicradar-dnb-175/musicradar-drumnbass-175bpm"
DNB_ESS = "packs/musicradar-dnb-essentials/D_B Essentials"
BESPOKE170 = "packs/musicradar-bespoke-breaks/musicradar-free-bespoke-breaks-samples/170bpm"
JUNGLE170 = "packs/musicradar-jungle/musicradar-90s-jungle-samples/170bpm"
PERC = "packs/musicradar-percussion/musicradar-percussion-samples"
VCSL_FM = "packs/vcsl/Electrophones/TX81Z/FM Piano"
VCSL_HARP = "packs/vcsl/Chordophones/Composite Chordophones/Concert Harp"
VCSL_VIBE_SOFT = "packs/vcsl/Idiophones/Struck Idiophones/Vibraphone/Soft Mallets"
VCSL_VIBE_BOW = "packs/vcsl/Idiophones/Struck Idiophones/Vibraphone/Bowed"
VCSL_CHIMES = "packs/vcsl/Idiophones/Struck Idiophones/Hand Chimes"


# ================================================================ キックの配置とサイドチェイン

def _kick_positions(bar: int) -> list[int]:
    """Liquid DnB の基本ツーステップ (0, 10)。0–15 小節は完全無音、16–23 は心拍のように穏やか。"""
    if bar < SUBMERGE or bar in bars((BREAK2, ASCENT2)) or bar >= DISSOLVE:
        return []
    if bar in bars((SUBMERGE, ASCENT1)):
        return [0, 10] if bar >= SUBMERGE + 4 else [0]
    if bar in BUILDS:
        rel = bar - (ASCENT1 if bar < DROP1 else ASCENT2)
        return [0, 10] if rel < 4 else []
    h = hole(bar)
    if bar in CLIMAX_BARS and bar % 8 == 7:
        pts = [0, 6, 10]
    elif bar in DROPS and bar % 4 == 3:
        pts = [0, 10, 14]
    else:
        pts = [0, 10]
    return [p for p in pts if p < h]


KICK_BEATS = [
    b * 4 + p / 4.0
    for b in range(BARS)
    if b >= ASCENT1
    for p in _kick_positions(b)
]


def sidechain(depth: float, release: float = 0.52) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム・グルーヴ


def kick() -> np.ndarray:
    """丸みと芯のあるクリーンな Liquid キック（44 Hz サイン胴鳴り）。
    Submerge（16–23 小節）では 260 Hz ローパスで遠くの心拍のようにそっと鳴らす。"""
    n = int(0.24 * SR)
    t = np.arange(n) / SR
    freq = 44.0 + 125.0 * np.exp(-t / 0.030) + 420.0 * np.exp(-t / 0.004)
    body = saturate(sine(freq, n) * np.exp(-t / 0.095), 1.40)
    body = bell(body, 250.0, -4.5, 1.0)
    click = hp(mono(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepAHit-Kick01.wav"))[:n], 320.0)
    hit = body.copy()
    add(hit, click, 0, 0.44)
    hit = fade(hp(hit, 28.0), 0.0003, 0.035)
    hit = soft_clip(hit, 0.78 * max(float(np.abs(hit).max()), 1e-6))

    submerged_hit = lp(hit, 260.0, order=3) * 0.52

    out = np.zeros(N)
    for b in range(BARS):
        if b in bars((SUBMERGE, ASCENT1)):
            for p in _kick_positions(b):
                add(out, submerged_hit, b * BAR + p * S16, 0.75 if p == 0 else 0.62)
            continue
        lv = (
            db(-2.2) if b >= OGROOVE + 8
            else db(-1.0) if (b in BUILDS or b >= OGROOVE)
            else 1.0
        )
        for p in _kick_positions(b):
            vel = lv * (0.90 if p == 10 else 0.80 if p in (6, 14) else 1.0)
            add(out, hit, b * BAR + p * S16, vel)
    return stereo(out)


def snare() -> np.ndarray:
    """抜けの良いクリーンな Liquid スネア + +5 ms レイドバックの人間的なゴーストスネア。"""
    punch = fade(load(f"{DNB_ESS}/Drum Hits/D_B Snare 01.wav")[: int(0.16 * SR)], 0, 0.045)
    body = fade(hp(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepBHit-Snare01.wav")[: int(0.22 * SR)], 180.0), 0, 0.055)
    rim_snap = fade(hp(load("One Shots/Drums/Rim/Rim Clean Thin Res.wav")[: int(0.08 * SR)], 1000.0), 0, 0.03)

    main_hit = np.zeros((int(0.24 * SR), 2))
    add(main_hit, punch, 0, 0.68)
    add(main_hit, body, 0, 0.80)
    add(main_hit, rim_snap, 0, 0.30)
    main_hit = hp(main_hit, 165.0)

    ghost_hit = fade(hp(load(f"{DNB_ESS}/Drum Hits/Jungle Snare 01.wav")[: int(0.09 * SR)], 420.0), 0, 0.035)
    laid_back = int(0.005 * SR)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b not in FULL_SUB:
            continue
        h = hole(b)
        lv = db(-2.0) if b >= OGROOVE + 8 else db(-0.8) if b >= OGROOVE else 1.0
        for p in (4, 12):
            if p < h:
                add(out, main_hit, b * BAR + p * S16, lv * (1.0 if p == 4 else 0.96))
        if b < OGROOVE + 8:
            for p, v in ((7, 0.22), (9, 0.18), (15, 0.25)):
                if p < h:
                    add(out, ghost_hit, b * BAR + p * S16 + laid_back, lv * v)

    out *= gap()
    wet = reverb(out, rt60=0.80, predelay=0.012, bright=0.58, lowcut=600.0, seed=11)
    out = hp(out + wet * db(-13.0), 170.0)
    return soft_clip(out, 0.56 * max(float(np.abs(out).max()), 1e-6))


def _load_170(path: str, bars_len: int) -> np.ndarray:
    """170 BPM 素材を原速（伸縮劣化ゼロ）で GRID.bar に切りそろえる。"""
    raw = load(path, trim_db=None)
    out = np.zeros((bars_len * BAR, 2))
    n = min(len(raw), len(out))
    out[:n] = raw[:n]
    return fade(out, 0.001, 0.003)


def clean_break() -> np.ndarray:
    """170 BPM 原速のクリーンで軽やかなローリング・ブレイク（360 Hz 以上のみ残し濁りを防ぐ）。"""
    b_main = split(_load_170(f"{DNB170}/Beats/Samples/DnBk1BeatB170-01a.wav", 2))
    b_var = split(_load_170(f"{DNB170}/Beats/Samples/DnBk1BeatB170-02a.wav", 2))
    b_air = _load_170(f"{BESPOKE170}/BBr_BeatStyleB_170-01.wav", 1)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b < ASCENT1 or b in bars((BREAK2, ASCENT2)) or b >= DISSOLVE + 4:
            continue
        if b in BUILDS:
            rel = b - (ASCENT1 if b < DROP1 else ASCENT2)
            add(out, b_main[b % 2], b * BAR, 0.25 + 0.65 * rel / 8.0)
        elif b >= DISSOLVE:
            add(out, b_main[b % 2], b * BAR, 0.65 * (1.0 - (b - DISSOLVE) / 5.0))
        elif b in CLIMAX_BARS and b % 4 == 3:
            add(out, b_var[b % 2], b * BAR, 0.92)
            add(out, hp(b_air, 2200.0), b * BAR, 0.45)
        elif b in DROPS:
            add(out, b_main[b % 2], b * BAR, 0.88)
            add(out, hp(b_air, 2400.0), b * BAR, 0.38)
        else:
            add(out, b_main[b % 2], b * BAR, 0.78)

    out *= gap()
    cutoff = automate([
        (0, 900), (24, 1100), (31.5, 11000), (32, 16000),
        (56, 16000), (64, 1400), (71.5, 13000), (72, 16000),
        (136, 12000), (140, 1800), (BARS + TAIL, 1200),
    ], log=True)
    out = svf(out, cutoff, q=0.75)
    out = hp(out, 360.0)
    out = widen(out, 1.30, above=900.0)
    out *= sidechain(0.32, 0.35)
    out = soft_clip(out, 0.54 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10000.0, 2.0)


def jungle_chop() -> np.ndarray:
    """ここぞの場面（フレーズ末尾、Ascent 2、Climax、Drift のアクセント）だけに差し込む
    170 BPM 原速ジャングルチョップ。"""
    ja1 = split(_load_170(f"{JUNGLE170}/Jungle_BeatA_170_01.wav", 2))
    jd1 = split(_load_170(f"{JUNGLE170}/Jungle_BeatD_170_01.wav", 2))

    def chop_bar(seg: np.ndarray, order: list[int]) -> np.ndarray:
        y = np.zeros((BAR, 2))
        for dst_i, src_i in enumerate(order):
            piece = seg[src_i * S16 : (src_i + 1) * S16]
            add(y, fade(piece, 0.001, 0.003), dst_i * S16)
        return y

    chop_roll = chop_bar(jd1[0], [0, 1, 2, 3, 4, 5, 4, 5, 10, 11, 12, 13, 12, 13, 14, 15])
    chop_sync = chop_bar(ja1[1], [0, 1, 4, 5, 6, 7, 4, 5, 10, 11, 12, 13, 4, 5, 12, 13])

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b in bars((DROP1, DRIFT)) and b % 4 == 3:
            add(out, chop_roll if b % 8 == 7 else ja1[b % 2], b * BAR, 0.85)
        elif b in bars((DRIFT, BREAK2)) and b % 2 == 1:
            add(out, ja1[b % 2], b * BAR, 0.72)
        elif b in bars((ASCENT2 + 4, DROP2)):
            add(out, jd1[b % 2], b * BAR, 0.45 + 0.40 * (b - (ASCENT2 + 4)) / 4.0)
        elif b in bars((DROP2, CLIMAX)) and b % 4 == 3:
            add(out, chop_sync if b % 8 == 7 else jd1[b % 2], b * BAR, 0.85)
        elif b in bars((CLIMAX, GLIDE)):
            add(out, chop_sync if b % 4 == 3 else jd1[b % 2], b * BAR, 0.88)
        elif b in bars((REPRISE, REPRISE + 8)) and b % 4 == 3:
            add(out, chop_roll, b * BAR, 0.80)

    out *= gap()
    out = hp(out, 420.0)
    out = bell(out, 2200.0, -2.0, 1.0)
    out = widen(out, 1.25, above=900.0)
    out *= sidechain(0.35, 0.35)
    return soft_clip(out, 0.48 * max(float(np.abs(out).max()), 1e-6))


def rim_perc() -> np.ndarray:
    """クリーンで有機的なグルーヴの核: リムサイドスティック + ウッディなコンガ微細タップ。"""
    rng = np.random.default_rng(201)
    side = fade(hp(load("One Shots/Drums/Rim/Rim Sidestick Soft Dry Session.aif")[: int(0.14 * SR)], 350.0), 0, 0.05)
    rim_t = fade(hp(load("One Shots/Drums/Rim/Rim Tight.aif")[: int(0.09 * SR)], 500.0), 0, 0.03)
    cng_hi = fade(hp(load(f"{PERC}/Conga/Single_Hit_07.wav")[: int(0.11 * SR)], 220.0), 0, 0.04)
    cng_lo = fade(hp(load(f"{PERC}/Conga/Single_Hit_04.wav")[: int(0.13 * SR)], 180.0), 0, 0.045)

    pat_rim = [(4, 0.72, -0.22), (10, 0.42, 0.30), (12, 0.68, -0.18), (15, 0.32, 0.24)]
    pat_cng = [(2, cng_hi, 0.55, 0.44), (6, cng_lo, 0.62, -0.42), (9, cng_hi, 0.45, 0.38),
               (11, cng_lo, 0.52, -0.35), (14, cng_hi, 0.60, 0.48)]

    loop_intro = np.zeros((4 * BAR, 2))
    loop_full = np.zeros((4 * BAR, 2))
    for bar_i in range(4):
        for pos, v, p in pat_rim:
            jit = int(rng.uniform(0.001, 0.004) * SR)
            add(loop_intro, pan(mono(side), p), bar_i * BAR + pos * S16 + jit, v * rng.uniform(0.9, 1.08))
            add(loop_full, pan(mono(rim_t if pos in (10, 15) else side), p),
                bar_i * BAR + pos * S16 + jit, v * 0.85 * rng.uniform(0.9, 1.08))
        for pos, hit, v, p in pat_cng:
            jit = int(rng.uniform(0.001, 0.005) * SR)
            add(loop_intro, pan(mono(hit), p), bar_i * BAR + pos * S16 + jit, v * 0.70 * rng.uniform(0.88, 1.08))
            add(loop_full, pan(mono(hit), p), bar_i * BAR + pos * S16 + jit, v * rng.uniform(0.88, 1.08))

    out = place(split(loop_intro), bars((CURRENT, ASCENT1), (DISSOLVE, DISSOLVE + 8)))
    out += place(split(loop_full), bars((ASCENT1, BREAK2), (ASCENT2, DISSOLVE)))
    out *= gap()
    level = automate([
        (0, 0.0), (8, 0.45), (16, 0.78), (24, 0.85), (32, 1.0),
        (56, 1.0), (56.2, 0.0), (64, 0.0), (64.2, 0.75), (72, 1.0),
        (136, 0.90), (144, 0.15), (144.2, 0.0), (BARS + TAIL, 0.0),
    ])
    out = hp(out * level[:, None], 240.0)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.55, lowcut=500.0, seed=14)
    out = out + wet * db(-12.5)
    return soft_clip(out, 0.46 * max(float(np.abs(out).max()), 1e-6))


def hats_ride() -> np.ndarray:
    """透き通った 16 分ローリングハット＋シェイカー＋爽快な 8 分リキッドライド。"""
    rng = np.random.default_rng(202)
    h1 = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 04.wav")[: int(0.045 * SR)], 1400.0), 0, 0.018)
    h2 = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 09.wav")[: int(0.045 * SR)], 1400.0), 0, 0.018)
    h_op = fade(hp(load(f"{DNB_ESS}/Drum Hits/D_B Hat 12.wav")[: int(0.16 * SR)], 1800.0), 0, 0.055)
    shk = fade(hp(load(f"{DNB170}/Drum Kits/Drum Hits A/DnBk1DHitA-Shaker01.wav")[: int(0.075 * SR)], 2000.0), 0, 0.03)
    ride = fade(hp(load(f"{DNB170}/Drum Kits/Drum Hits A/DnBk1DHitA-Ride02.wav")[: int(0.30 * SR)], 1500.0), 0, 0.14)

    loop_shk = np.zeros((4 * BAR, 2))
    loop_hat = np.zeros((4 * BAR, 2))
    loop_ride = np.zeros((4 * BAR, 2))
    vel_h = [0.72, 0.26, 0.56, 0.32, 0.42, 0.28, 0.64, 0.34,
             0.70, 0.26, 0.54, 0.34, 0.40, 0.28, 0.66, 0.36]
    swing = int(0.003 * SR)

    for i in range(64):
        off = swing if i % 2 == 1 else 0
        sv = [0.85, 0.32, 0.62, 0.38][i % 4] * rng.uniform(0.90, 1.08)
        add(loop_shk, pan(mono(shk), 0.30), i * S16 + off, sv)
        hv = vel_h[i % 16] * rng.uniform(0.90, 1.08)
        add(loop_hat, pan(mono(h1 if i % 2 == 0 else h2), -0.22 if i % 2 == 0 else 0.18), i * S16 + off, hv)
        if i % 8 == 6:
            add(loop_hat, pan(mono(h_op), -0.28), i * S16, 0.46 * rng.uniform(0.92, 1.06))
        if i % 2 == 0:
            rv = (0.82 if i % 4 == 2 else 0.46) * rng.uniform(0.92, 1.06)
            add(loop_ride, pan(mono(ride), -0.26), i * S16, rv)

    out = place(split(loop_shk), bars((CURRENT, BREAK2), (ASCENT2, DISSOLVE + 8))) * 0.62
    out += place(split(loop_hat), bars((SUBMERGE, BREAK2), (ASCENT2, DISSOLVE))) * 0.90
    out += place(split(loop_ride), bars((DROP1 + 8, DRIFT), (DROP2, OGROOVE))) * 0.68
    out *= gap()
    level = automate([
        (0, 0.0), (8, 0.38), (16, 0.62), (24, 0.80), (32, 1.0),
        (136, 0.92), (144, 0.18), (144.5, 0.0), (BARS + TAIL, 0.0),
    ])
    out = hp(out * level[:, None], 1100.0)
    out = soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10500.0, 3.2)


def fills() -> np.ndarray:
    """Ascent 1 & 2 の端正なスネア／リムロールと、抜きを飾る繊細なフィル。"""
    sn = fade(hp(load(f"{DNB175}/Drum Kits/Samples/DnBk2TwoStepAHit-Snare01.wav")[: int(0.17 * SR)], 200.0), 0, 0.05)
    rim = fade(hp(load("One Shots/Drums/Rim/Rim Tight.aif")[: int(0.09 * SR)], 450.0), 0, 0.03)
    out = np.zeros((N, 2))

    def build_roll(start_bar: int, intense: bool) -> None:
        steps: list[float] = []
        for bar in range(8):
            div = [4, 4, 8, 8, 16, 16, 16, 32][bar]
            count = div if bar < 7 else div // 2
            for i in range(count):
                steps.append(bar * 16 + i * 16 / div)
        for pos in steps:
            prog = pos / 120.0
            hit = repitch(sn if prog > 0.35 else rim, 5.5 * prog**2)
            vel = (0.20 + 0.68 * prog**1.5) * (1.0 if (pos * 2) % 2 == 0 else 0.76)
            start = start_bar * BAR + int(pos * S16)
            add(out, hit, start, vel)
            if intense and prog > 0.5 and pos % 2 == 0:
                add(out, repitch(rim, 3.0 * prog), start, vel * 0.40)

    build_roll(ASCENT1, intense=False)
    build_roll(ASCENT2, intense=True)

    def crisp_fill(bar: int, positions: list[float], rise: float = 2.0) -> None:
        for k, pos in enumerate(positions):
            p = k / max(1, len(positions) - 1)
            add(out, repitch(sn, rise * p), bar * BAR + int(pos * S16), 0.38 + 0.42 * p)

    crisp_fill(DROP1 + 7, [12, 13, 14, 15], 2.0)
    crisp_fill(DROP1 + 15, [12, 14, 15], 1.5)
    crisp_fill(DRIFT + 7, [12, 13, 14, 14.5, 15], 3.0)
    crisp_fill(DROP2 + 7, [12, 13, 14, 15], 2.5)
    crisp_fill(DROP2 + 15, [12, 13, 13.5, 14, 14.5, 15, 15.5], 4.0)
    crisp_fill(CLIMAX + 7, [12, 13, 14, 15], 2.0)
    crisp_fill(REPRISE + 7, [12, 14, 15], 1.5)

    wet = reverb(out, rt60=1.2, predelay=0.012, bright=0.55, lowcut=480.0, seed=15)
    return hp(out + wet * db(-12.5), 180.0)


# ================================================================ ベース（32 小節目に初解禁！）


def sub() -> np.ndarray:
    """深く滑らかな純サブベース（41.2〜55.0 Hz、E1〜A1）。
    最初の 32 小節は完全に温存し、Drop 1 で解禁する。
    2 発目のキック（16 分 10 番目）と呼吸を合わせて転がり感を出す。"""
    x = np.zeros(N)
    for b in range(BARS):
        if b not in FULL_SUB:
            continue
        c = CHORDS[b % 8]
        f1, f2 = midi_hz(c.sub), midi_hz(c.sub2)
        freqs = np.full(BAR, f1)
        if f1 != f2:
            mid_i = 2 * BEAT
            glide = int(0.065 * SR)
            freqs[mid_i : mid_i + glide] = np.geomspace(f1, f2, glide)
            freqs[mid_i + glide :] = f2
        elif b in CLIMAX_BARS and b % 4 == 2:
            step_i = 10 * S16
            glide = int(0.045 * SR)
            f_up = midi_hz(c.sub + 2)
            freqs[step_i : step_i + glide] = np.geomspace(f1, f_up, glide)
            freqs[step_i + glide : 14 * S16] = f_up
            freqs[14 * S16 : 14 * S16 + glide] = np.geomspace(f_up, f1, glide)

        seg = sine(freqs, BAR)
        groove_env = np.ones(BAR)
        dip_a, dip_b = int(8.8 * S16), int(10.0 * S16)
        groove_env[dip_a:dip_b] = np.linspace(1.0, 0.58, dip_b - dip_a)
        groove_env[dip_b : dip_b + int(0.025 * SR)] = np.linspace(0.58, 1.0, int(0.025 * SR))
        seg = saturate(seg * groove_env * 0.92, 1.32) * ((46.0 / f1) ** 0.28)
        lv = 0.82 if b >= OGROOVE else 1.0
        add(x, fade(seg, 0.005, 0.008), b * BAR, lv)

    x *= gap()[:, 0]
    x = hp(lp(x, 135.0, order=3), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.94, release=0.52, curve=1.5)
    return stereo(x)


def warm_bass() -> np.ndarray:
    """クリーンでベルベットのような低中域アナログベース（85〜650 Hz）。"""
    out = np.zeros((N, 2))
    for b in range(BARS):
        if b not in FULL_SUB:
            continue
        c = CHORDS[b % 8]
        f1, f2 = midi_hz(c.bass), midi_hz(c.bass2)
        freqs = np.full(BAR, f1)
        if f1 != f2:
            mid_i = 2 * BEAT
            glide = int(0.075 * SR)
            freqs[mid_i : mid_i + glide] = np.geomspace(f1, f2, glide)
            freqs[mid_i + glide :] = f2

        l_sig = saw(freqs * 0.9965, BAR, 0.0) * 0.55 + saw(freqs * 1.0035, BAR, 0.25) * 0.55 + sine(freqs, BAR) * 0.45
        r_sig = saw(freqs * 0.9958, BAR, 0.41) * 0.55 + saw(freqs * 1.0042, BAR, 0.73) * 0.55 + sine(freqs, BAR) * 0.45
        seg = np.stack([l_sig, r_sig], axis=1)
        t_bar = np.arange(BAR) / BAR
        seg *= (0.84 + 0.16 * np.sin(2.0 * np.pi * 2.0 * t_bar))[:, None]
        rms = float(np.sqrt((seg**2).mean())) + 1e-9
        seg = seg / rms * 0.28
        lv = 0.65 if b >= OGROOVE else 1.0
        add(out, fade(seg, 0.008, 0.012), b * BAR, lv)

    out *= gap()
    lfo = 1.0 + 0.16 * np.sin(2.0 * np.pi * np.arange(N) / (4 * BAR))
    cutoff = automate([
        (0, 320), (32, 580), (48, 480), (72, 660), (88, 760),
        (96, 540), (120, 400), (136, 300), (BARS + TAIL, 280),
    ], log=True) * lfo
    out = svf(out, cutoff, q=0.95, poles=4)
    out = saturate(hp(out, 85.0), 1.32)
    low = lp(out, 280.0)
    out = out - low + stereo(mono(low))
    out = out * sidechain(0.76, 0.52)
    return soft_clip(out, 0.56 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ ハーモニーと主役メロディ


def fm_piano() -> np.ndarray:
    """VCSL FM Piano（c4=60、vl2）による、躍動的で華やかなジャジー・リキッドカッティング。"""
    pat_soft = [(0, 3, 0.78), (6, 2, 0.64), (10, 2, 0.68)]
    comp_a = [(0, 2, 0.94), (3, 1, 0.68), (6, 2, 0.84), (10, 2, 0.88), (14, 1, 0.68)]
    comp_b = [(0, 2, 0.90), (4, 1, 0.62), (6, 2, 0.86), (11, 2, 0.80), (14, 2, 0.74)]

    def render_bar(c: Chord, pat: list[tuple[int, int, float]]) -> np.ndarray:
        seg = np.zeros((BAR + int(0.38 * SR), 2))
        for pos, dur, vel in pat:
            length = int(dur * S16 * 1.15) + int(0.08 * SR)
            for i, m in enumerate(c.pad):
                x = sampled(VCSL_FM, m, match="vl2", c4=60)[:length]
                x = fade(x, 0.001, 0.06)
                p = -0.38 + 0.76 * (i / max(1, len(c.pad) - 1))
                add(seg, pan(mono(x), p), pos * S16 + i * int(0.004 * SR), vel * (0.88 if i > 0 else 1.0))
        return seg

    segs_soft = [render_bar(c, pat_soft) for c in CHORDS]
    segs_full = [render_bar(c, comp_a if i % 2 == 0 else comp_b) for i, c in enumerate(CHORDS)]

    out = place(segs_soft, bars((CURRENT, ASCENT1), (GLIDE, REPRISE), (OGROOVE, OGROOVE + 8))) * 0.72
    out += place(segs_full, bars((DROP1, BREAK2), (DROP2, GLIDE), (REPRISE, OGROOVE)))
    out *= gap()
    out = hp(out, 210.0)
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
    octave = key // 12 - 2
    name = NOTE_NAMES[key % 12] + (f" {-octave}" if octave < 0 else str(octave))
    x = load(f"Multisamples/Grand Piano/GrandPiano {name} mf.aif")
    x = repitch(x, m - key)[:length]
    return fade(x, 0.0, 0.16) * vel


def piano() -> np.ndarray:
    """Submerge、Deep Break、Reprise（メロディユニゾン）、Dissolve/End を彩るグランドピアノ。"""
    out = np.zeros((N, 2))

    def chord_bar(bar: int, soft: float = 1.0) -> None:
        c = CHORDS[bar % 8]
        for pos, vel in ((0, 0.95), (6, 0.68), (10, 0.74), (14, 0.58)):
            start = bar * BAR + pos * S16
            ring = min(int(0.90 * BAR), (bar + 1) * BAR - start + int(0.16 * BAR))
            notes = ([c.bass] + list(c.pad)) if pos == 0 else list(c.pad[1:])
            for i, m in enumerate(notes):
                add(out, _piano_note(m, vel * soft * (0.85 if i > 0 else 1.0), ring),
                    start + i * int(0.010 * SR))

    for b in bars((SUBMERGE, ASCENT1)):
        chord_bar(b, 0.74)
    for b in bars((ASCENT1, ASCENT1 + 4)):
        chord_bar(b, 0.70 - 0.14 * (b % 4))
    for b in bars((BREAK2, ASCENT2)):
        chord_bar(b, 1.0)
    for b in bars((ASCENT2, ASCENT2 + 4)):
        chord_bar(b, 0.85 - 0.16 * (b % 4))

    for b, pos, length, m in MELODY_MAIN:
        start = (REPRISE + b) * BAR + pos * S16
        ring = int(length * S16 * 1.4) + int(0.18 * SR)
        add(out, _piano_note(m, 0.72, ring), start)

    for i, m in enumerate([40, 48, 52, 59, 60, 62, 67, 71]):
        add(out, _piano_note(m, 0.84, int(3.8 * BAR)), BARS * BAR + i * int(0.022 * SR))

    out = hp(out, 95.0)
    wet = reverb(out, rt60=2.8, predelay=0.025, bright=0.45, lowcut=340.0, seed=24)
    return shelf(out + wet * db(-11.0), 6500.0, 1.2)


def liquid_chords() -> np.ndarray:
    """Surface〜Submerge・Deep Break では透明なシルクパッド、ドロップでは厚みと広がりのある
    リキッド・スーパーソウ和音が開く 2 面性のハーモニー層。"""
    rng = np.random.default_rng(305)
    n = BAR + int(0.45 * SR)
    pad_env = adsr(n, BAR - int(0.02 * SR), 0.10, 0.5, 0.88, 0.22)[:, None]
    drop_env = adsr(n, BAR - int(0.015 * SR), 0.014, 0.4, 0.86, 0.07)[:, None]

    pad_segs = []
    drop_segs = []
    for c in CHORDS:
        p_seg = np.zeros((n, 2))
        for m in c.pad:
            f = midi_hz(m)
            x = (
                pan(saw(f * 0.9965, n, rng.random()), -0.78)
                + pan(saw(f * 1.0035, n, rng.random()), 0.78)
                + stereo(sine(f, n)) * 0.55
            )
            p_seg += x * pad_env
        pad_segs.append(p_seg)

        d_seg = np.zeros((n, 2))
        for i, m in enumerate(c.pad + c.top):
            f = midi_hz(m)
            x = supersaw(f, n, rng, 18.0, 1.0) * 0.38
            x[:, 0] += supersaw(f, n, rng, 22.0, 0.0)[:, 0] * 0.72
            x[:, 1] += supersaw(f, n, rng, 15.0, 0.0)[:, 1] * 0.72
            d_seg += x * drop_env * (0.90 if i < len(c.pad) else 0.54)
        drop_segs.append(d_seg)

    out_pad = place(pad_segs, bars((SURFACE, ASCENT1), (DRIFT, ASCENT2), (GLIDE, REPRISE), (OGROOVE, BARS)))
    out_drop = place(drop_segs, bars((ASCENT1, DRIFT), (ASCENT2, GLIDE), (REPRISE, OGROOVE)))

    # End の余韻
    end_n = 3 * BAR
    end_seg = np.zeros((end_n, 2))
    end_env = adsr(end_n, int(1.5 * BAR), 0.25, 0.9, 0.85, 1.3)[:, None]
    for m in CHORDS[0].pad:
        f = midi_hz(m)
        end_seg += (
            pan(saw(f * 0.9965, end_n, rng.random()), -0.8)
            + pan(saw(f * 1.0035, end_n, rng.random()), 0.8)
            + stereo(sine(f, end_n)) * 0.6
        ) * end_env
    add(out_pad, end_seg, BARS * BAR)

    # pad 層と drop 層の音圧差をそろえ、Surface / Break / Glide が飛び出さないようにする
    p_rms = float(np.sqrt(np.mean([float((s**2).mean()) for s in pad_segs]))) + 1e-9
    d_rms = float(np.sqrt(np.mean([float((s**2).mean()) for s in drop_segs]))) + 1e-9
    out = out_pad * (d_rms / p_rms) * 0.72 + out_drop * 1.0
    out *= gap()
    lfo = 1.0 + 0.16 * np.sin(2.0 * np.pi * np.arange(N) / (8 * BAR))
    cutoff = automate([
        (0, 560), (8, 900), (16, 1250), (24, 900), (31.5, 5800),
        (32, 10500), (48, 10500), (48.1, 2000), (56, 1400), (64, 1100),
        (71.5, 6500), (72, 11500), (88, 12500), (96, 2600), (104, 9500),
        (120, 1400), (136, 950), (144, 680), (BARS + TAIL, 480),
    ], log=True) * lfo
    level = automate([
        (0, 0.78), (16, 0.70), (24, 0.42), (31.5, 0.90), (32, 1.0),
        (48, 0.72), (56, 0.85), (64, 0.45), (71.5, 0.94), (72, 1.0),
        (88, 1.0), (96, 0.75), (104, 0.95), (120, 0.55), (136, 0.72),
        (144, 0.68), (BARS + TAIL, 0.55),
    ])
    out = svf(out, cutoff, q=0.85, poles=4) * level[:, None]
    out = bell(hp(out, 230.0), 420.0, -2.5, 0.9)
    low = lp(out, 320.0)
    out = out - low + stereo(mono(low))
    out = out * sidechain(0.72, 0.54)
    wet = reverb(out, rt60=2.6, predelay=0.024, bright=0.50, lowcut=380.0, seed=21)
    out = shelf(out * db(-1.0) + wet * db(-10.5), 10500.0, 2.0)
    return soft_clip(out, 0.60 * max(float(np.abs(out).max()), 1e-6))


def _lead_voice(freq: float, gate_n: int, vel: float, rng: np.random.Generator) -> np.ndarray:
    """Pelagic Drift 系の抜けと透明感を持つ、短くキレのある Liquid リード。
    ポルタメント・ビブラートは使わず、16 分の輪郭をクリーンに立てる。"""
    n = gate_n + int(0.10 * SR)
    t = np.arange(n) / SR
    x = supersaw(freq, n, rng, 12.0, 0.70) * 0.68
    x += stereo(square(freq, n, rng.random(), pw=0.35)) * 0.22
    fm = np.sin(2 * np.pi * freq * t + 1.3 * np.exp(-t / 0.018) * np.sin(2 * np.pi * freq * 3.0 * t))
    x += stereo(fm) * 0.20
    x = svf(x, 3600.0 + 5800.0 * vel * np.exp(-t / 0.10), q=0.85)
    return x * (adsr(n, gate_n, 0.003, 0.09, 0.66, 0.032) * vel)[:, None]


def _render_melody(notes: list[tuple[int, int, int, int]], transpose: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    segs = [np.zeros((BAR + int(0.35 * SR), 2)) for _ in range(8)]
    for b, pos, length, m in notes:
        gate_n = int(length * S16 * 0.80)
        # 強拍をわずかに立て、16 分の細かい経過音を軽やかに抑えて自然なグルーヴにする
        vel = 0.96 if pos in (0, 4, 8) else 0.84 if pos % 2 == 0 else 0.74
        add(segs[b], _lead_voice(midi_hz(m + transpose), gate_n, vel, rng), pos * S16)
    return segs


def lead() -> np.ndarray:
    """キレの良い 16 分刻みで爽快に駆け抜ける主役リード。"""
    main_segs = _render_melody(MELODY_MAIN, 0, seed=401)
    climax_segs = _render_melody(MELODY_CLIMAX, 0, seed=402)
    climax_oct = _render_melody(MELODY_CLIMAX, 12, seed=403)

    out = place(main_segs, bars((ASCENT1 + 4, DRIFT), (ASCENT2 + 4, CLIMAX), (REPRISE, REPRISE + 8)))
    out += place(climax_segs, bars((CLIMAX, GLIDE)))
    out += place(climax_oct, bars((CLIMAX, GLIDE))) * 0.25

    cutoff = automate([
        (0, 700), (28, 900), (31.5, 4500), (32, 12500), (48, 12500),
        (68, 950), (71.5, 4800), (72, 13000), (88, 14000), (112, 12000), (BARS + TAIL, 12000),
    ], log=True)
    level = automate([
        (0, 0.0), (27.9, 0.0), (28, 0.30), (31.5, 0.72), (32, 1.0), (48, 1.0), (48.1, 0.0),
        (67.9, 0.0), (68, 0.34), (71.5, 0.76), (72, 1.0), (96, 1.0), (96.1, 0.0),
        (103.9, 0.0), (104, 0.92), (112, 0.92), (112.1, 0.0), (BARS + TAIL, 0.0),
    ])
    out = svf(out, cutoff, q=0.8) * level[:, None]
    out *= gap()
    out = hp(out, 280.0)
    out = out * sidechain(0.32, 0.42)
    out = out + delay(out, 3 * S16 / SR, 0.34, 4200.0, repeats=6) * db(-12.0)
    wet = reverb(out, rt60=1.6, predelay=0.024, bright=0.52, lowcut=480.0, seed=22)
    out = shelf(bell(out + wet * db(-12.0), 2000.0, 1.8, 0.9), 9000.0, 1.4)
    return soft_clip(out, 0.50 * max(float(np.abs(out).max()), 1e-6))


def harp() -> np.ndarray:
    """VCSL Concert Harp（c4=60、mf1）。
    Surface/Dissolve では水面の雫、ドロップ・ビルド・グライドでは Pelagic Drift 同様に
    16 分の液体アルペジオを煌めかせて曲の厚みと爽快感を作る。"""
    arp_idx = [0, 2, 1, 3, 4, 2, 3, 5, 4, 3, 2, 4, 5, 3, 2, 1]
    sparse_pts = [(0, 0, 0.74, -0.42), (6, 2, 0.64, 0.36), (11, 4, 0.76, -0.22), (14, 5, 0.62, 0.48)]

    def h_note(m: int, length: int, vel: float, p: float) -> np.ndarray:
        x = sampled(VCSL_HARP, m, match="mf1", c4=60)[:length]
        return pan(mono(fade(x, 0.001, 0.045)), p) * vel

    droplets = []
    full_segs = []
    for c in CHORDS:
        seg_s = np.zeros((BAR + int(0.55 * SR), 2))
        for pos, idx, vel, p in sparse_pts:
            add(seg_s, h_note(c.arp[idx], int(0.42 * SR), vel, p), pos * S16)
        droplets.append(seg_s)

        seg_f = np.zeros((BAR + int(0.24 * SR), 2))
        for pos, idx in enumerate(arp_idx):
            vel = 0.92 if pos in (0, 4, 8, 12) else 0.56 if pos % 2 == 0 else 0.40
            p = -0.55 + 1.10 * (idx / 5.0)
            add(seg_f, h_note(c.arp[idx], int(0.18 * SR), vel, p), pos * S16)
        full_segs.append(seg_f)

    out = place(droplets, bars((SURFACE, ASCENT1), (BREAK2, ASCENT2), (OGROOVE + 8, BARS)))
    out += place(full_segs, bars((ASCENT1, BREAK2), (ASCENT2, OGROOVE + 8)))

    # セクションの境目に澄んだハープ・グリッサンド
    scale_em = [64, 66, 67, 69, 71, 72, 74, 76, 78, 79, 81, 83, 86]
    for target_bar in (DROP1, BREAK2, DROP2, CLIMAX, DISSOLVE):
        start = target_bar * BAR - int(0.42 * BAR)
        step = int(0.42 * BAR / len(scale_em))
        for k, m in enumerate(scale_em):
            p = -0.58 + 1.16 * (k / (len(scale_em) - 1))
            add(out, h_note(m, int(0.30 * SR), 0.38 + 0.36 * k / len(scale_em), p), start + k * step)

    out *= gap()
    out = bell(hp(out, 380.0), 2200.0, 1.8, 0.9)
    out = out * sidechain(0.30, 0.40)
    out = soft_clip(out, 0.50 * max(float(np.abs(out).max()), 1e-6))
    out = out + delay(out, 3 * S16 / SR, 0.35, 4600.0, repeats=6) * db(-11.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.55, lowcut=480.0, seed=25)
    return out + wet * db(-11.5)


def micro_arp() -> np.ndarray:
    """エレクトロニカ的な緻密さと厚みを加える、ステレオ定位の 16 分マイクロプラック。
    Submerge の後半から静かにフィルターを開き、ドロップでハープと絡み合う。"""
    rng = np.random.default_rng(451)
    pat = [0, 3, 2, 5, 1, 4, 2, 5, 3, 1, 4, 2, 5, 4, 3, 1]
    accents = {0, 3, 6, 8, 11, 14}

    def mpluck(freq: float, vel: float, pos_pan: float) -> np.ndarray:
        n = int(0.14 * SR)
        t = np.arange(n) / SR
        x = saw(freq, n) * 0.55 + square(freq * 2.0, n, 0.25, pw=0.3) * 0.28 + sine(freq * 3.0, n) * 0.15
        x = svf(x, 420.0 + 4800.0 * vel * np.exp(-t / 0.028), q=1.9, poles=4)
        x *= np.minimum(1.0, t / 0.0015) * np.exp(-t / 0.040) * vel
        return pan(x, pos_pan)

    segs = []
    for c in CHORDS:
        seg = np.zeros((BAR + int(0.16 * SR), 2))
        for i in range(16):
            m = c.arp[pat[i]]
            vel = 1.0 if i in accents else 0.45
            p = rng.uniform(-0.74, 0.74)
            add(seg, mpluck(midi_hz(m), vel, p), i * S16)
        segs.append(seg)

    out = place(segs, bars((SUBMERGE + 4, BREAK2), (ASCENT2, OGROOVE)))
    out *= gap()
    cutoff = automate([
        (0, 900), (20, 1200), (24, 2400), (31.5, 6500), (32, 9000),
        (48, 9500), (56, 3500), (64, 2200), (71.5, 7200), (72, 9500),
        (88, 11000), (104, 9500), (120, 3200), (BARS + TAIL, 1800),
    ], log=True)
    level = automate([
        (0, 0.0), (19.9, 0.0), (20, 0.35), (24, 0.65), (32, 1.0),
        (56, 1.0), (56.2, 0.0), (63.9, 0.0), (64, 0.55), (72, 1.0),
        (119.5, 0.85), (120.2, 0.0), (BARS + TAIL, 0.0),
    ])
    out = svf(out, cutoff, q=0.9) * level[:, None]
    out = hp(out, 420.0)
    out = out * sidechain(0.44, 0.42)
    out = soft_clip(out, 0.54 * max(float(np.abs(out).max()), 1e-6))
    out = out + delay(out, 3 * S16 / SR, 0.36, 4400.0, repeats=6) * db(-10.5)
    wet = reverb(out, rt60=1.6, predelay=0.018, bright=0.55, lowcut=550.0, seed=26)
    return out + wet * db(-12.5)


def chime_vibe() -> np.ndarray:
    """VCSL Hand Chimes（c4=72）+ Vibraphone Soft Mallets（c4=72、MIDI >= 60）。"""
    out = np.zeros((N, 2))

    # 1. Hand Chimes（Surface, Current, Deep Break, Dissolve）
    for b in bars((SURFACE, SUBMERGE), (BREAK2, ASCENT2), (DISSOLVE, BARS)):
        c = CHORDS[b % 8]
        for idx, (pos, vel, p) in enumerate(((0, 0.65, -0.55), (10, 0.50, 0.55))):
            m = c.top[idx % len(c.top)]
            x = sampled(VCSL_CHIMES, m, c4=72)[: int(1.6 * SR)]
            x = fade(x, 0.002, 0.45)
            add(out, pan(mono(x), p), b * BAR + pos * S16, vel)

    # 2. Vibraphone Soft Mallets
    def add_vibe_seq(notes: list[tuple[int, int, int, int]], bar_starts: list[int], decay_s: float, scale: float) -> None:
        for base in bar_starts:
            for k, (b, pos, length, m) in enumerate(notes):
                dur = int(min(decay_s, length * S16 / SR + 0.28) * SR)
                x = sampled(VCSL_VIBE_SOFT, m, match="v2", c4=72)[:dur]
                x = fade(x, 0.001, min(0.16, dur / SR * 0.5))
                p = -0.35 if k % 2 == 0 else 0.35
                add(out, pan(mono(x), p), (base + b) * BAR + pos * S16, scale)

    add_vibe_seq(VIBES_INTIMATE, [SUBMERGE, BREAK2], 0.58, 0.85)
    add_vibe_seq(VIBES_COUNTER, [DROP1 + 8, DROP2 + 8, CLIMAX, REPRISE], 0.38, 0.78)

    out *= gap()
    out = hp(out, 360.0)
    out = out + delay(out, 3 * S16 / SR, 0.42, 4800.0, repeats=6) * db(-9.5)
    wet = reverb(out, rt60=2.6, predelay=0.026, bright=0.55, lowcut=500.0, seed=27)
    out = out + wet * db(-10.0)
    return soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))


def shimmer_fx() -> np.ndarray:
    """VCSL Bowed Vibraphone（c4=72）による無重力の高域ハロー + 風と波のようなクリーン FX。"""
    out = np.zeros((N, 2))

    bow_n = BAR + int(1.0 * SR)
    bow_segs = []
    for c in CHORDS:
        seg = np.zeros((bow_n, 2))
        for idx, m in enumerate((c.top[0], c.top[-1])):
            bw = sampled(VCSL_VIBE_BOW, m, c4=72)[:bow_n]
            bw = fade(bw, 0.28, 0.42)
            seg += pan(mono(bw), -0.72 if idx == 0 else 0.72) * 0.55
        bow_segs.append(seg)

    halo = place(bow_segs, bars((SURFACE, ASCENT1), (BREAK2, ASCENT2 + 4), (CLIMAX, GLIDE), (DISSOLVE, BARS)))
    end_n = 3 * BAR
    for idx, m in enumerate((71, 79)):
        bw = fade(sampled(VCSL_VIBE_BOW, m, c4=72)[:end_n], 0.35, 1.3)
        add(halo, pan(mono(bw), -0.70 if idx == 0 else 0.70) * 0.55, BARS * BAR)
    halo = hp(halo, 420.0)
    halo = halo * sidechain(0.38, 0.52)
    halo_wet = reverb(halo, rt60=4.5, predelay=0.032, bright=0.50, lowcut=450.0, seed=28)
    out += halo * db(-3.5) + halo_wet * db(-6.0)

    crash = hp(load(f"{DNB_ESS}/Drum Hits/D_B Cymbal 01.wav"), 550.0)
    sub_drop = fade(load(f"{DNB_ESS}/FX/Sub Drop.wav")[: int(2.2 * SR)], 0.002, 0.45)
    fx_buf = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tonal: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 280.0 * (38.0**p), q=2.2, mode="bp") * 1.6
        x += svf(noise(n, seed + 1), 600.0 * (22.0**p), q=0.8, mode="hp") * 0.20 * p[:, None]
        if tonal:
            f = 164.81 * (4.0**p)
            x += stereo(svf(sine(f, n) * 0.6 + saw(f * 1.005, n) * 0.35, 700.0 + 4200.0 * p, q=1.0)) * 0.24
        x *= (p**2.3)[:, None] * level
        add(fx_buf, fade(x, 0.0, 0.015), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 8000.0 * (0.03**p), q=1.5, mode="lp")
        x *= ((1.0 - p) ** 2.6)[:, None] * level
        add(fx_buf, fade(x, 0.006, 0.0), start_bar * BAR)

    up(SUBMERGE, 2, 0.35, 710, False)
    up(DROP1 - 0.5, 7.5, 0.85, 712, True)
    up(BREAK2, 2, 0.42, 714, False)
    up(DROP2 - 0.5, 7.5, 0.92, 716, True)
    up(CLIMAX, 2, 0.50, 718, False)
    up(REPRISE, 2, 0.45, 720, False)

    for b, lv, seed in ((DROP1, 0.72, 730), (BREAK2, 0.48, 732), (DROP2, 0.78, 734),
                        (CLIMAX, 0.58, 736), (DISSOLVE, 0.45, 738)):
        down(b, 4, lv, seed)

    for b, lv in ((DROP1, 0.78), (DROP1 + 8, 0.46), (DROP2, 0.82), (CLIMAX, 0.65), (REPRISE, 0.55)):
        add(fx_buf, crash, b * BAR, lv * 0.44)

    rev_n = 2 * BAR
    rev_src = np.zeros((rev_n, 2))
    add(rev_src, crash, 0)
    rev_src = rev_src + reverb(rev_src, rt60=2.2, bright=0.6, lowcut=550.0, seed=750)
    rev = fade(rev_src[::-1], 0.25, 0.004) * 0.32
    for b in (SUBMERGE, DROP1, BREAK2, DROP2, CLIMAX, REPRISE):
        add(fx_buf, rev, b * BAR - rev_n)

    for b, lv in ((BREAK2, 0.42), (DISSOLVE, 0.38)):
        add(fx_buf, sub_drop, b * BAR, lv)

    fx_wet = reverb(hp(fx_buf, 260.0), rt60=2.5, predelay=0.02, bright=0.55, lowcut=450.0, seed=29)
    out += (fx_buf + fx_wet * db(-10.0)) * 0.72
    return soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ ミックス

REF_DROP = (DROP1, DRIFT)
REF_BREAK = (BREAK2, ASCENT2)

TRACKS = [
    Part("Kick", kick, -15.0, REF_DROP, 14, 4),
    Part("Snare", snare, -27.0, REF_DROP, 15, 4),
    Part("CleanBrk", clean_break, -21.5, REF_DROP, 16, 4),
    Part("JngChop", jungle_chop, -24.5, (CLIMAX, GLIDE), 28, 4),
    Part("RimPerc", rim_perc, -26.0, REF_DROP, 13, 4),
    Part("HatsRide", hats_ride, -25.0, REF_DROP, 17, 4),
    Part("Fills", fills, -24.5, (ASCENT1, DROP1), 29, 8),
    Part("Sub", sub, -16.5, REF_DROP, 9, 8),
    Part("WarmBass", warm_bass, -19.0, REF_DROP, 22, 8),
    Part("FMPiano", fm_piano, -21.5, REF_DROP, 18, 8),
    Part("Piano", piano, -19.5, REF_BREAK, 19, 8),
    Part("Chords", liquid_chords, -19.0, REF_DROP, 24, 8),
    Part("Lead", lead, -18.5, REF_DROP, 12, 8),
    Part("Harp", harp, -23.5, REF_DROP, 21, 8),
    Part("MicroArp", micro_arp, -23.5, REF_DROP, 20, 8),
    Part("ChimeVib", chime_vibe, -23.5, REF_BREAK, 26, 8),
    Part("ShimFX", shimmer_fx, -25.0, (ASCENT1, DROP1), 41, 8),
]
