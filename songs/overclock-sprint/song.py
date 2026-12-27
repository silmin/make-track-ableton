"""「Overclock Sprint」: 174 BPM / F# フリジアンドミナントの J-Core / Hard Trance / Hardcore。

シャープで硬質な高速 4 つ打ちハードトランス／J-Core。

特徴:
- 174 BPM のタイトな 4 つ打ちハードキック（56 Hz 基音）に、16 分で過剰に刻まない
  王道の「裏拍 8 分ハードトランスベース（OffBass）」と滑らかにサイドチェインする純サブ（SubDrive）を組み合わせる。
- サイケデリックな「みょんみょん」系スクエルチ／レーザー（高 Q フィルター掃引）を排し、
  硬質でクールな 16 分シーケンス（SharpSeq・HardLead・CyberArp・SparkTop）、
  キレのあるスタッカートピアノ（StaccPno）、16 分トランスゲート和音（GateChrd）、
  174 BPM 原速グリッチパーカッション（RideGlch）で緻密かつノンストップに駆け抜ける。
- ボーカルチョップなし。
"""

from __future__ import annotations

from functools import lru_cache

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
    widen,
)

TITLE = "Overclock Sprint"
GRID = Grid(174, bars=160, tail=4)
LIMITER = (6.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (32, 16)  # Live のループ範囲 (開始小節, 小節数)。Overdrive

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクションの開始小節（合計 160 小節 + 余韻 4 小節 ≈ 3:46）
BOOT = 0         # 0–8:   フィルターした 16 分シーケンス＋グリッチの導入
IGNITE = 8       # 8–16:  4 つ打ちキック＋ハット＋控えめ裏拍ベース始動
SPRINT1 = 16     # 16–32: 本格 4 つ打ち＋裏拍 8 分ハードベース＋SharpSeq＋スタッカートピアノ
OVERDRV = 32     # 32–48: 16 分ハードリード＋トランスゲート和音＋909 ライド全開
SHIFTB = 48      # 48–64: オクターブ跳ね裏拍ベース＋硬質シンセスタブ＋グリッチ強調
RUSHC = 64       # 64–80: ルート上昇展開＋高域アルプ＋ピアノカスケード
COOLANT = 80     # 80–96: ノンストップ催眠トンネル（前半ハーフタイム低域＋ゲート、後半ビルド）
SPRINT2 = 96     # 96–112: 第 2 波ハードトランス突入
CLIMAX = 112     # 112–128: 最終オーバークロック（全レイヤー全開＋オクターブリード）
AFTERB = 128     # 128–144: ハードスタブと裏拍ベースで余勢を駆るアウトラン
OUTRO = 144      # 144–160: DJ つなぎしろ〜硬質なクールダウン

SECTIONS = [
    ("Boot", BOOT, 8),
    ("Ignition", IGNITE, 8),
    ("Sprint A1", SPRINT1, 16),
    ("Overdrive", OVERDRV, 16),
    ("Shift B", SHIFTB, 16),
    ("Rush C", RUSHC, 16),
    ("Coolant", COOLANT, 16),
    ("Sprint A2", SPRINT2, 16),
    ("Final Overclock", CLIMAX, 16),
    ("Afterburn", AFTERB, 16),
    ("Cooldown", OUTRO, 16),
    ("End", BARS, TAIL),
]

MAIN_BASS_BARS = set(bars((IGNITE, COOLANT), (SPRINT2, OUTRO + 8)))
BOUNCE_BARS = set(bars((SHIFTB, RUSHC), (AFTERB, OUTRO)))
KICK_BARS = set(bars((IGNITE, COOLANT), (SPRINT2, OUTRO + 8)))
HALF_KICK_BARS = set(bars((COOLANT, COOLANT + 8)))

HOLES = {
    IGNITE + 7: 14,
    COOLANT + 15: 8,
}


def hole(bar: int) -> int:
    return HOLES.get(bar, 16)


@lru_cache(maxsize=None)
def gap() -> np.ndarray:
    g = np.ones(N)
    ramp = int(0.003 * SR)
    for b, pos in HOLES.items():
        start = b * BAR + pos * S16
        g[start - ramp : start] = np.linspace(1.0, 0.0, ramp)
        g[start : (b + 1) * BAR] = 0.0
    return g[:, None]


# ================================================================ 音階・ルート進行（F# Phrygian Dominant / F#）

def bass_root(bar: int) -> int:
    """小節ごとのベースルート MIDI。低音高さ中央が A#1(34) 近辺になるよう F#/A#/B/C#/G で展開。"""
    m8 = bar % 8
    if bar in bars((RUSHC, COOLANT)) or bar in bars((CLIMAX + 8, AFTERB)):
        return [34, 34, 35, 35, 37, 37, 35, 31][m8]
    if bar in BOUNCE_BARS:
        return [34, 34, 37, 35, 34, 31, 35, 37][m8]
    return [34, 34, 34, 31, 34, 34, 35, 37][m8]


def power_chord(bar: int) -> list[int]:
    """濁りのない開いたパワーコード＋オクターブボイシング（短 2 度の密集は避ける）。"""
    r = bass_root(bar)
    if r == 31:    # G5 / Gmaj
        return [55, 62, 67, 71]
    if r == 35:    # Bm / B5
        return [59, 62, 66, 71]
    if r == 37:    # C#5 / C#
        return [61, 66, 68, 73]
    return [54, 61, 66, 70]  # F#3, C#4, F#4, A#4


# ================================================================ キック配置とサイドチェイン

KICK_BEATS = (
    [b * 4 + q for b in sorted(KICK_BARS) for q in range(4) if q * 4 < hole(b)]
    + [b * 4 + q for b in sorted(HALF_KICK_BARS) for q in (0, 2)]
)


def sidechain(depth: float, release: float = 0.48) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ 1. ドラム・ベース核


def hard_kick() -> np.ndarray:
    """174 BPM ハードコア／ハードトランス用の硬質で締まった 4 つ打ちキック（56 Hz 基音）。"""
    n = int(0.165 * SR)
    t = np.arange(n) / SR
    freq = 56.0 + 400.0 * np.exp(-t / 0.011) + 1900.0 * np.exp(-t / 0.0016)
    env = np.minimum(1.0, t / 0.0004) * np.exp(-t / 0.056)
    tail_cut = np.where(t > 0.115, np.exp(-(t - 0.115) / 0.014), 1.0)
    hit = saturate(sine(freq, n) * env * tail_cut, 1.55)
    hit = bell(hit, 420.0, -6.0, 0.85)
    hit = bell(hit, 2600.0, 1.2, 1.2)
    hit = fade(hp(hit, 30.0), 0.0002, 0.016)
    hit = soft_clip(hit, 0.72 * max(float(np.abs(hit).max()), 1e-6))

    sub_hit = lp(hit, 240.0, order=3) * 0.78

    out = np.zeros(N)
    for b in sorted(KICK_BARS):
        h = hole(b)
        lv = db(-1.5) if b < SPRINT1 or b >= OUTRO else 1.0
        for q in range(4):
            if q * 4 < h:
                add(out, hit, b * BAR + q * BEAT, lv)
    for b in sorted(HALF_KICK_BARS):
        for q in (0, 2):
            add(out, sub_hit, b * BAR + q * BEAT, 0.82)
    return stereo(out)


def _offbeat_bass_note(freq: float, length: int, vel: float, bright: float = 1.0) -> np.ndarray:
    """8 分音符 1 発ぶんしっかり鳴る、王道の硬質ハードトランス／J-Core 裏拍ベース。
    16 分の過剰な連打をせず、キックの隙間を太くシャープに埋める。"""
    n = length
    t = np.arange(n) / SR
    # 位相 0 開始の厚いノコギリ波＋矩形波サブ層
    x = saw(freq, n, 0.0) * 0.72 + saw(freq * 2.0, n, 0.0) * 0.28 + square(freq, n, 0.0, pw=0.45) * 0.30
    fc = 140.0 + (1250.0 * bright * vel) * np.exp(-t / 0.055)
    x = svf(x, fc, q=1.0, poles=4)
    env = np.minimum(1.0, t / 0.005) * np.exp(-t / 0.14)
    env = np.minimum(env, np.linspace(1.0, 0.0, n) * 6.0)
    return saturate(x * env * vel, 1.75)


def off_bass() -> np.ndarray:
    """4 つ打ちキックのちょうど裏（8 分裏: pos 2, 6, 10, 14）で鳴る、王道ハードトランス／J-Core ベース。"""
    out = np.zeros(N)
    note_n = int(S16 * 2.05)  # 8 分音符ぶんしっかり鳴らす
    for b in range(BARS):
        if b < IGNITE or b >= OUTRO + 8:
            continue
        r = bass_root(b)
        f_root = midi_hz(r)
        f_oct = midi_hz(r + 12)
        h = hole(b)

        if b in bars((COOLANT, COOLANT + 16)):
            rel = b - COOLANT
            bright = 0.30 + 0.65 * (rel / 16.0)
            lv = 0.45 + 0.45 * (rel / 16.0)
            for pos in (2, 6, 10, 14):
                if pos < h:
                    add(out, _offbeat_bass_note(f_root, note_n, lv, bright), b * BAR + pos * S16)
            continue

        if b in MAIN_BASS_BARS:
            lv = 0.68 if b < SPRINT1 else 0.74 if b >= OUTRO else 1.0
            bright = 0.65 if b < SPRINT1 else 0.72 if b >= OUTRO else 1.15
            for q, pos in enumerate((2, 6, 10, 14)):
                if pos < h:
                    # Shift B / Afterburn と 4 小節目の最後だけオクターブ上に軽快に跳ねる（130 Hz 突出を防ぐため音量を整える）
                    oct_up = (b in BOUNCE_BARS and q == 3) or (b % 4 == 3 and q == 3 and b >= OVERDRV)
                    f = f_oct if oct_up else f_root
                    v = lv * (0.72 if oct_up else 1.0)
                    add(out, _offbeat_bass_note(f, note_n, v, bright), b * BAR + pos * S16)
            # 4 小節目末尾だけさりげなく 16 分の推進力ピックアップ（1 発のみ）
            if b % 4 == 3 and b >= SPRINT1 and b < OUTRO and 15 < h:
                add(out, _offbeat_bass_note(f_root, int(S16 * 0.95), lv * 0.58, bright * 0.9), b * BAR + 15 * S16)

    out = hp(lp(out, 860.0, order=2), 75.0)
    out = bell(out, 130.0, 2.0, 0.9)
    out = bell(out, 420.0, -4.5, 0.9)
    out = soft_clip(out, 0.36 * max(float(np.abs(out).max()), 1e-6))
    return stereo(out)


def sub_drive() -> np.ndarray:
    """16 分で刻まず滑らかにうねるモノラル純サブ（46〜69 Hz）。
    4 つ打ちキックに綺麗にサイドチェインして、低域の土台を揺るぎなく支える。"""
    x = np.zeros(N)
    for b in range(BARS):
        if b < SPRINT1 or b >= OUTRO + 8 or b in bars((COOLANT, COOLANT + 8)):
            continue
        r = bass_root(b)
        f_sub = midi_hz(r if r <= 34 else r - 12)
        if f_sub < 38.0:
            f_sub *= 2.0
        seg = saturate(sine(f_sub, BAR, 0.0) * 0.92, 1.48)
        lv = 0.70 if b >= OUTRO or b in bars((COOLANT + 8, SPRINT2)) else (0.90 if r == 31 else 1.0)
        add(x, fade(seg, 0.004, 0.006), b * BAR, lv)

    x *= gap()[:, 0]
    x = hp(lp(x, 105.0, order=3), 30.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.94, release=0.52, curve=1.5)
    return stereo(x)


def clap_snare() -> np.ndarray:
    """2 拍目・4 拍目でキレよく締める 909 クラップ＋ハードスネア。"""
    clp = fade(hp(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.18 * SR)], 280.0), 0, 0.05)
    snr = fade(hp(load("packs/musicradar-dnb-essentials/D_B Essentials/Drum Hits/Jungle Snare 06.wav")[: int(0.14 * SR)], 500.0), 0, 0.04)
    hit = np.zeros((int(0.20 * SR), 2))
    add(hit, clp, 0, 0.85)
    add(hit, snr, 0, 0.45)

    out = np.zeros((N, 2))
    for b in bars((OVERDRV, COOLANT), (SPRINT2 + 8, OUTRO)):
        h = hole(b)
        for q in (1, 3):
            if q * 4 < h:
                add(out, hit, b * BAR + q * BEAT)
    out *= gap()
    wet = reverb(out, rt60=0.75, predelay=0.01, bright=0.65, lowcut=650.0, seed=11)
    out = hp(out + wet * db(-12.5), 300.0)
    return soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))


def hats_909() -> np.ndarray:
    """素直でキレの良い 909 ハット。
    左右ピンポンや Haas 遅延（double/widen）を使わず、自然な 16 分クローズハット＋裏拍オープン 909 ハットで締める。"""
    rng = np.random.default_rng(701)
    ch = fade(hp(load("One Shots/Drums/Hihat/Hihat Closed 909.aif")[: int(0.042 * SR)], 2500.0), 0, 0.016)
    oh = fade(hp(load("One Shots/Drums/Hihat/Hihat Open 909.aif")[: int(0.125 * SR)], 2600.0), 0, 0.048)

    loop_ch = np.zeros((4 * BAR, 2))
    loop_oh = np.zeros((4 * BAR, 2))
    # 素直な 16 分の表裏バランス（冒頭でオープンハットが無くても歪にならない）
    vel_c = [0.72, 0.30, 0.48, 0.34]
    for i in range(64):
        v = vel_c[i % 4] * rng.uniform(0.94, 1.06)
        add(loop_ch, pan(mono(ch), 0.10), i * S16, v)
        if i % 4 == 2:
            add(loop_oh, pan(mono(oh), -0.08), i * S16, 0.90 * rng.uniform(0.95, 1.05))

    out = place(split(loop_ch), bars((IGNITE, COOLANT), (COOLANT + 8, BARS)))
    out += place(split(loop_oh), bars((SPRINT1, COOLANT), (SPRINT2, OUTRO + 8)))
    out *= gap()
    level = automate([
        (0, 0.0), (7.99, 0.0), (8, 0.85), (15.99, 0.85), (16, 1.0), (79.99, 1.0),
        (80, 0.0), (87.99, 0.0), (88, 0.55), (95.99, 0.90), (96, 1.0), (143.99, 1.0),
        (144, 0.85), (151.99, 0.85), (152, 0.60), (160, 0.0), (BARS + TAIL, 0.0),
    ])
    out = hp(out * level[:, None], 2400.0)
    out = soft_clip(out, 0.58 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10000.0, 3.8)


def ride_glitch() -> np.ndarray:
    """Overdrive・Climax・Afterburn を突き抜ける 909 ライド＋174 BPM 原速グリッチパーカッション。"""
    rng = np.random.default_rng(702)
    ride = fade(hp(load("One Shots/Drums/Ride/Ride 909.aif")[: int(0.24 * SR)], 2400.0), 0, 0.10)
    loop_r = np.zeros((4 * BAR, 2))
    for i in range(64):
        if i % 2 == 0:
            v = (0.88 if i % 4 == 2 else 0.48) * rng.uniform(0.92, 1.06)
            add(loop_r, pan(mono(ride), -0.24), i * S16, v)

    def load174(name: str) -> np.ndarray:
        raw = load(f"packs/musicradar-glitch-drums/musicradar-glitch-drums-samples/174bpm/{name}", trim_db=None)
        y = np.zeros((BAR, 2))
        n = min(len(raw), BAR)
        y[:n] = raw[:n]
        return hp(fade(y, 0.001, 0.003), 2400.0)

    g_pair = [load174("GD_BeatProcA_174-01.wav"), load174("GD_BeatProcH_174-01.wav")]

    out = place(split(loop_r), bars((OVERDRV, SHIFTB), (RUSHC + 8, COOLANT), (CLIMAX, OUTRO))) * 0.72
    out += place(g_pair, bars((BOOT, IGNITE), (SPRINT1, COOLANT), (SPRINT2, OUTRO + 8))) * 0.58
    out *= gap()
    out = widen(hp(out, 2200.0), 1.4, above=2500.0)
    out = soft_clip(out, 0.54 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10500.0, 3.5)


def fills() -> np.ndarray:
    """8 / 16 小節ごとの高速 16 分・32 分ロールと Coolant 後半のビルドロール。"""
    sn = fade(hp(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.15 * SR)], 260.0), 0, 0.05)
    out = np.zeros((N, 2))

    def roll_bar(bar: int, positions: list[float], pitch_max: float = 5.0) -> None:
        for k, pos in enumerate(positions):
            p = k / max(1, len(positions) - 1)
            add(out, repitch(sn, pitch_max * p), bar * BAR + int(pos * S16), 0.35 + 0.58 * p)

    for rel in range(8):
        div = [4, 4, 8, 8, 16, 16, 16, 32][rel]
        count = div if rel < 7 else div // 2
        for i in range(count):
            pos = rel * 16 + i * 16 / div
            prog = pos / 120.0
            add(out, repitch(sn, 7.0 * prog**2), (COOLANT + 8) * BAR + int(pos * S16), 0.22 + 0.72 * prog**1.5)

    for b in (7, 15, 31, 47, 63, 79, 111, 127, 143):
        roll_bar(b, [12, 13, 14, 14.5, 15, 15.5], 4.5)

    wet = reverb(out, rt60=0.9, predelay=0.01, bright=0.6, lowcut=500.0, seed=12)
    return hp(out + wet * db(-12.5), 240.0)


# ================================================================ 2. 硬質 J-Core / Hard Trance シンセ＆ピアノ群


def sharp_seq() -> np.ndarray:
    """レゾナンスによる『みょんみょん』を排した、シャープで硬質な 16 分 J-Core シンセシーケンス。
    クールなパルス＋ノコギリ波の鋭いプラックが全編を機械的に突き抜ける。"""
    rng = np.random.default_rng(704)
    pat_a = [
        (0, 1), (7, 0), (12, 1), (0, 0), (7, 0), (10, 1), (7, 0), (12, 0),
        (0, 1), (12, 0), (7, 1), (1, 0), (7, 0), (10, 1), (12, 0), (7, 0),
    ]
    pat_b = [
        (0, 1), (12, 0), (7, 1), (10, 0), (12, 1), (7, 0), (4, 0), (7, 1),
        (0, 1), (7, 0), (10, 1), (12, 0), (16, 1), (12, 0), (7, 1), (10, 0),
    ]

    def pluck_hit(midi: int, accent: int) -> np.ndarray:
        n = int(S16 * 0.94)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        # クールで硬質なデチューンノコギリ＋細いパルス波（Q は 1.0 で素直に締める）
        x = supersaw(f, n, rng, 10.0, 0.75) * 0.65 + stereo(square(f, n, 0.0, pw=0.25)) * 0.35
        fc = 520.0 + (4200.0 if accent else 1900.0) * np.exp(-t / (0.030 if accent else 0.020))
        x = svf(x, fc, q=1.05, poles=4)
        env = np.minimum(1.0, t / 0.0012) * np.exp(-t / (0.042 if accent else 0.028))
        return saturate(x * (env * (1.0 if accent else 0.60))[:, None], 1.35)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b >= OUTRO + 8:
            continue
        base_m = 42 + (bass_root(b) - 34)
        pat = pat_b if (b in BOUNCE_BARS or b % 4 == 3) else pat_a
        h = hole(b)
        for pos, (semi, acc) in enumerate(pat):
            if pos < h:
                add(out, pluck_hit(base_m + semi, acc), b * BAR + pos * S16)

    cutoff = automate([
        (0, 1400), (8, 3200), (16, 5500), (32, 7200), (48, 7000),
        (64, 6800), (80, 1900), (96, 7200), (112, 8200), (128, 7000),
        (144, 2800), (152, 1100), (BARS + TAIL, 800),
    ], log=True)
    out = svf(out, cutoff, q=0.9)
    out = hp(out, 450.0) * sidechain(0.45, 0.42)
    out = widen(out, 2.4, above=450.0)
    out = out + delay(out, 3 * S16 / SR, 0.34, 4800.0, repeats=5) * db(-10.5)
    return soft_clip(out, 0.36 * max(float(np.abs(out).max()), 1e-6))


def hard_lead() -> np.ndarray:
    """16 分 1 マス中心の硬質・高速 J-Core / Hard Trance リードシーケンス（F# フリジアンドミナント）。"""
    rng = np.random.default_rng(705)
    seq_main = [
        [66, 73, 70, 67, 66, 70, 73, 78, 73, 70, 67, 70, 73, 76, 73, 70],
        [67, 74, 71, 67, 66, 70, 73, 74, 73, 70, 67, 66, 70, 73, 70, 67],
        [66, 73, 78, 73, 70, 73, 76, 73, 70, 67, 70, 73, 78, 76, 74, 73],
        [71, 74, 73, 70, 67, 70, 73, 71, 70, 67, 66, 67, 70, 73, 76, None],
    ]
    seq_rush = [
        [73, 78, 76, 73, 70, 73, 78, 82, 78, 76, 73, 70, 73, 76, 78, 76],
        [74, 79, 76, 74, 73, 76, 78, 79, 78, 76, 74, 73, 76, 78, 76, 74],
        [73, 78, 82, 78, 76, 78, 81, 78, 76, 73, 76, 78, 82, 81, 79, 78],
        [76, 79, 78, 76, 74, 76, 78, 76, 74, 73, 70, 73, 76, 78, 82, None],
    ]

    def pluck(midi: int, vel: float) -> np.ndarray:
        n = int(S16 * 1.15)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        x = supersaw(f, n, rng, 14.0, 0.72) * 0.68
        x += stereo(square(f * 2.0, n, rng.random(), pw=0.30)) * 0.18
        fm = np.sin(2 * np.pi * f * t + 1.5 * np.exp(-t / 0.015) * np.sin(2 * np.pi * f * 3.0 * t))
        x += stereo(fm) * 0.20
        x = svf(x, 2200.0 + 6800.0 * vel * np.exp(-t / 0.032), q=1.05)
        env = np.minimum(1.0, t / 0.0015) * np.exp(-t / 0.036)
        return x * (env * vel)[:, None]

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b not in bars((OVERDRV, SHIFTB), (RUSHC, COOLANT), (SPRINT2 + 8, AFTERB)):
            continue
        pat = seq_rush[b % 4] if b in bars((RUSHC, COOLANT), (CLIMAX, AFTERB)) else seq_main[b % 4]
        h = hole(b)
        for pos, m in enumerate(pat):
            if m is None or pos >= h:
                continue
            vel = 1.0 if pos in (0, 3, 6, 8, 11, 14) else 0.70 if pos % 2 == 1 else 0.56
            add(out, pluck(m, vel), b * BAR + pos * S16)
            if b in bars((CLIMAX, AFTERB)) and pos in (0, 3, 6, 8, 11, 14):
                add(out, pluck(m + 12, vel * 0.42), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 420.0)
    out = out * sidechain(0.35, 0.38)
    out = out + delay(out, 3 * S16 / SR, 0.35, 5000.0, repeats=5) * db(-11.0)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.60, lowcut=600.0, seed=22)
    out = widen(shelf(out + wet * db(-13.5), 9500.0, 2.0), 2.35, above=450.0)
    return soft_clip(out, 0.40 * max(float(np.abs(out).max()), 1e-6))


def cyber_arp() -> np.ndarray:
    """全編の硬質な高速推進力を支える 16 分メカニカル・アルペジオ。"""
    rng = np.random.default_rng(706)
    steps = [0, 7, 12, 1, 7, 12, 16, 7, 0, 12, 7, 1, 12, 16, 12, 7]

    def blip(midi: int, vel: float, p: float) -> np.ndarray:
        n = int(S16 * 0.90)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        x = saw(f, n, 0.0) * 0.6 + square(f, n, 0.5, pw=0.25) * 0.4
        x = svf(x, 650.0 + 5200.0 * vel * np.exp(-t / 0.020), q=1.4, poles=4)
        x *= np.minimum(1.0, t / 0.001) * np.exp(-t / 0.026) * vel
        return pan(x, p)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b >= OUTRO + 12:
            continue
        h = hole(b)
        base = 54 + (bass_root(b) - 34)
        for pos in range(16):
            if pos >= h:
                continue
            vel = 0.95 if pos % 2 == 1 else 0.58
            p = rng.uniform(-0.84, 0.84)
            add(out, blip(base + steps[pos], vel, p), b * BAR + pos * S16)

    cutoff = automate([
        (0, 1800), (8, 3200), (16, 5500), (32, 8500), (48, 6000),
        (64, 9500), (80, 2200), (96, 8000), (112, 11000), (128, 7000),
        (144, 3000), (156, 1200), (BARS + TAIL, 900),
    ], log=True)
    level = automate([
        (0, 0.55), (8, 0.72), (16, 0.90), (32, 1.0), (80, 0.65),
        (96, 0.95), (112, 1.0), (144, 0.70), (156, 0.25), (BARS + TAIL, 0.0),
    ])
    out = svf(out, cutoff, q=0.95) * level[:, None]
    out *= gap()
    out = hp(out, 520.0)
    out = out * sidechain(0.45, 0.38)
    out = out + delay(out, 3 * S16 / SR, 0.32, 4800.0, repeats=5) * db(-11.5)
    out = widen(out, 2.3, above=520.0)
    return soft_clip(out, 0.33 * max(float(np.abs(out).max()), 1e-6))


PIANO_KEYS = [22, 25, 28, 31, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81,
              84, 87, 90, 92, 95, 98, 101, 104, 107]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _hard_piano(m: int, vel: float, length: int) -> np.ndarray:
    key = min(PIANO_KEYS, key=lambda k: abs(k - m))
    octave = key // 12 - 2
    name = NOTE_NAMES[key % 12] + (f" {-octave}" if octave < 0 else str(octave))
    x = load(f"Multisamples/Grand Piano/GrandPiano {name} f.aif")
    x = repitch(x, m - key)[:length]
    return fade(x, 0.0, min(0.035, length / SR * 0.45)) * vel


def stacc_piano() -> np.ndarray:
    """J-Core / Artcore のキレを象徴する、硬質アタックの 16 分スタッカートピアノ。
    みょんみょん系ザップの代わりに、鋭くクールな高音域の刻みでドライブ感を作る。"""
    # 16 分の硬質なリズム刻み（表＋裏の鋭いアクセント）
    pat_a = [0, 3, 2, 1, 3, 2, 0, 3, 1, 2, 3, 0, 2, 3, 1, 2]
    accents = {0, 3, 6, 8, 11, 14}

    out = np.zeros((N, 2))
    note_len = int(S16 * 1.1)
    for b in bars((SPRINT1, COOLANT), (COOLANT + 8, OUTRO)):
        notes = [m + 12 for m in power_chord(b)]  # 高音域（F#4〜C#6）で硬質に抜ける
        h = hole(b)
        for pos in range(16):
            if pos >= h:
                continue
            m = notes[pat_a[pos] % len(notes)]
            vel = 1.0 if pos in accents else 0.56
            p = -0.74 if pos % 2 == 0 else 0.74
            add(out, pan(mono(_hard_piano(m, vel, note_len)), p), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 620.0)
    out = bell(out, 2800.0, 2.5, 1.0)
    out = out * sidechain(0.38, 0.40)
    out = out + delay(out, 3 * S16 / SR, 0.30, 5200.0, repeats=5) * db(-11.5)
    wet = reverb(out, rt60=1.2, predelay=0.014, bright=0.62, lowcut=650.0, seed=25)
    out = widen(out + wet * db(-13.5), 2.3, above=550.0)
    return soft_clip(out, 0.42 * max(float(np.abs(out).max()), 1e-6))


def gate_chords() -> np.ndarray:
    """16 分のトランスゲートで刻むワイドな硬質パワーコード和音。"""
    rng = np.random.default_rng(708)
    gate_pat = [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    g_bar = np.zeros(BAR)
    for i, on in enumerate(gate_pat):
        if on:
            a = i * S16
            z = a + int(S16 * 0.72)
            t = np.arange(z - a) / SR
            g_bar[a:z] = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.045)

    out = np.zeros((N, 2))
    for b in bars((OVERDRV, SHIFTB), (RUSHC, SPRINT2), (CLIMAX, AFTERB)):
        notes = power_chord(b)
        seg = np.zeros((BAR, 2))
        for m in notes:
            f = midi_hz(m)
            x = supersaw(f, BAR, rng, 20.0, 1.0) * 0.45
            x[:, 0] += supersaw(f, BAR, rng, 24.0, 0.0)[:, 0] * 0.75
            x[:, 1] += supersaw(f, BAR, rng, 17.0, 0.0)[:, 1] * 0.75
            seg += x
        seg *= g_bar[:, None]
        # Coolant 後半はキックのサイドチェインが抜けるため、ピーク突出を防ぐよう少し抑える
        lv = 0.68 if b in bars((COOLANT, SPRINT2)) else 1.0
        add(out, seg, b * BAR, lv)

    out *= gap()
    cutoff = automate([
        (0, 1200), (32, 7500), (48, 7500), (64, 5500), (80, 1400),
        (88, 3000), (95.5, 7200), (112, 9500), (128, 8200), (BARS + TAIL, 2000),
    ], log=True)
    out = svf(out, cutoff, q=0.9, poles=4)
    out = hp(out, 480.0)
    out = out * sidechain(0.65, 0.42)
    wet = reverb(out, rt60=1.8, predelay=0.02, bright=0.58, lowcut=550.0, seed=26)
    out = widen(shelf(out + wet * db(-12.0), 10000.0, 2.2), 2.5, above=480.0)
    return soft_clip(out, 0.40 * max(float(np.abs(out).max()), 1e-6))


def stab_seq() -> np.ndarray:
    """Shift B・Afterburn でグルーヴを押し出すキレのある硬質シンセスタブ。"""
    rng = np.random.default_rng(709)
    stab_pos = [(0, 1.0), (3, 0.75), (6, 0.90), (10, 0.85), (12, 0.70), (14, 0.92)]

    def stab_hit(notes: list[int], vel: float) -> np.ndarray:
        n = int(0.11 * SR)
        t = np.arange(n) / SR
        seg = np.zeros((n, 2))
        for m in notes:
            f = midi_hz(m)
            seg += supersaw(f, n, rng, 18.0, 0.85) * 0.5
        seg = svf(seg, 900.0 + 6500.0 * vel * np.exp(-t / 0.032), q=1.1, poles=4)
        env = np.minimum(1.0, t / 0.0015) * np.exp(-t / 0.038) * vel
        return saturate(seg * env[:, None], 1.5)

    out = np.zeros((N, 2))
    for b in bars((SHIFTB, RUSHC), (AFTERB, OUTRO)):
        notes = power_chord(b)
        h = hole(b)
        for pos, vel in stab_pos:
            if pos < h:
                add(out, stab_hit(notes, vel), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 420.0)
    out = out + delay(out, 3 * S16 / SR, 0.34, 4500.0, repeats=5) * db(-11.0)
    wet = reverb(out, rt60=1.2, predelay=0.015, bright=0.6, lowcut=550.0, seed=27)
    out = widen(out + wet * db(-13.0), 2.4, above=450.0)
    return soft_clip(out, 0.38 * max(float(np.abs(out).max()), 1e-6))


def spark_top() -> np.ndarray:
    """高域（1.2 kHz 以上）で火花のように弾ける 16 分クリスタル FM シーケンス。"""
    rng = np.random.default_rng(710)
    notes_hi = [78, 85, 82, 79, 78, 82, 85, 90, 85, 82, 79, 82, 85, 88, 85, 82]

    def spark(midi: int, vel: float, p: float) -> np.ndarray:
        n = int(S16 * 0.85)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        x = np.sin(2 * np.pi * f * t + 2.0 * np.exp(-t / 0.014) * np.sin(2 * np.pi * f * 2.0 * t))
        x *= np.minimum(1.0, t / 0.001) * np.exp(-t / 0.022) * vel
        return pan(x, p)

    out = np.zeros((N, 2))
    for b in bars((OVERDRV + 8, SHIFTB), (RUSHC + 8, COOLANT), (CLIMAX, AFTERB)):
        h = hole(b)
        for pos in range(16):
            if pos >= h:
                continue
            vel = 0.95 if pos in (1, 3, 7, 9, 13, 15) else 0.42
            add(out, spark(notes_hi[pos], vel, rng.uniform(-0.74, 0.74)), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 1200.0)
    out = out + delay(out, 3 * S16 / SR, 0.38, 6500.0, repeats=5) * db(-10.5)
    return shelf(soft_clip(out, 0.56 * max(float(np.abs(out).max()), 1e-6)), 10000.0, 2.0)


def atmos_pad() -> np.ndarray:
    """導入（Boot）・トンネル（Coolant）・終盤（Cooldown）を繋ぐ硬質なサイバー・アトモス。"""
    rng = np.random.default_rng(711)
    n = BAR + int(0.4 * SR)
    env = adsr(n, BAR, 0.25, 0.6, 0.85, 0.25)[:, None]
    out = np.zeros((N, 2))
    for b in bars((BOOT, SPRINT1), (COOLANT, SPRINT2), (OUTRO, BARS)):
        seg = np.zeros((n, 2))
        for m in power_chord(b):
            f = midi_hz(m)
            seg += (pan(saw(f * 0.996, n, rng.random()), -0.8) + pan(saw(f * 1.004, n, rng.random()), 0.8)) * env
        add(out, seg, b * BAR)
    end_n = 3 * BAR
    end_env = adsr(end_n, int(1.2 * BAR), 0.2, 0.8, 0.8, 1.2)[:, None]
    for m in (54, 61, 66):
        f = midi_hz(m)
        add(out, (pan(saw(f * 0.996, end_n, rng.random()), -0.8) + pan(saw(f * 1.004, end_n, rng.random()), 0.8)) * end_env, BARS * BAR)

    cutoff = automate([
        (0, 900), (8, 2200), (16, 1200), (80, 1400), (95.5, 4200), (96, 1200),
        (144, 1800), (160, 800), (BARS + TAIL, 500),
    ], log=True)
    out = svf(hp(out, 450.0), cutoff, q=0.95, poles=4)
    out = out * sidechain(0.55, 0.45)
    wet = reverb(out, rt60=3.2, predelay=0.025, bright=0.55, lowcut=500.0, seed=28)
    return out * db(-2.5) + wet * db(-7.0)


def hard_fx() -> np.ndarray:
    """みょんみょんする揺れを排した、シャープなノイズライザー／ダウンリフター、クラッシュ。"""
    crash = hp(load("One Shots/Drums/Cymbal/Crash 909.aif"), 600.0)
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int, tone: bool) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 380.0 * (32.0**p), q=1.8, mode="bp") * 1.6
        x += svf(noise(n, seed + 1), 800.0 * (18.0**p), q=0.8, mode="hp") * 0.25 * p[:, None]
        if tone:
            f = 185.0 * (4.0**p)  # ストレートに上がるクリーンなトランスライザー
            x += stereo(svf(saw(f, n) + saw(f * 1.006, n, 0.5), 900.0 + 6000.0 * p, q=0.9)) * 0.22
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0.0, 0.01), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 9500.0 * (0.03**p), q=1.6, mode="lp")
        x *= ((1.0 - p) ** 2.5)[:, None] * level
        add(out, fade(x, 0.004, 0.0), start_bar * BAR)

    up(IGNITE, 2, 0.50, 810, False)
    up(SPRINT1, 4, 0.70, 812, True)
    up(OVERDRV, 2, 0.55, 814, False)
    up(SHIFTB, 2, 0.55, 816, False)
    up(RUSHC, 2, 0.60, 818, False)
    up(SPRINT2, 7.5, 0.92, 820, True)
    up(CLIMAX, 4, 0.72, 822, True)
    up(AFTERB, 2, 0.55, 824, False)

    for b, lv, seed in ((SPRINT1, 0.75, 830), (OVERDRV, 0.65, 832), (SHIFTB, 0.65, 834),
                        (COOLANT, 0.70, 836), (SPRINT2, 0.85, 838), (CLIMAX, 0.80, 840), (OUTRO, 0.55, 842)):
        down(b, 4, lv, seed)

    for b, lv in ((IGNITE, 0.5), (SPRINT1, 0.85), (OVERDRV, 0.75), (SHIFTB, 0.70),
                  (RUSHC, 0.70), (SPRINT2, 0.92), (CLIMAX, 0.92), (AFTERB, 0.70)):
        add(out, crash, b * BAR, lv * 0.45)

    out = hp(out, 320.0)
    wet = reverb(out, rt60=2.0, predelay=0.015, bright=0.62, lowcut=500.0, seed=29)
    return soft_clip(out + wet * db(-10.5), 0.58 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ ミックス

REF_DROP = (OVERDRV, SHIFTB)

TRACKS = [
    Part("HardKick", hard_kick, -12.0, REF_DROP, 14, 4),
    Part("OffBass", off_bass, -17.0, REF_DROP, 22, 4),
    Part("SubDrive", sub_drive, -15.5, REF_DROP, 9, 4),
    Part("ClapSnr", clap_snare, -24.5, REF_DROP, 15, 4),
    Part("Hats909", hats_909, -18.5, REF_DROP, 17, 4),
    Part("RideGlch", ride_glitch, -19.0, REF_DROP, 16, 4),
    Part("Fills", fills, -24.5, (COOLANT + 8, SPRINT2), 29, 8),
    Part("SharpSeq", sharp_seq, -22.5, REF_DROP, 24, 4),
    Part("HardLead", hard_lead, -19.5, REF_DROP, 12, 4),
    Part("CyberArp", cyber_arp, -21.5, REF_DROP, 20, 4),
    Part("StaccPno", stacc_piano, -21.5, REF_DROP, 28, 4),
    Part("GateChrd", gate_chords, -20.0, REF_DROP, 19, 8),
    Part("StabSeq", stab_seq, -20.0, (SHIFTB, RUSHC), 18, 4),
    Part("SparkTop", spark_top, -23.0, (CLIMAX, AFTERB), 21, 4),
    Part("AtmosPad", atmos_pad, -26.5, (COOLANT, COOLANT + 8), 25, 8),
    Part("HardFX", hard_fx, -25.5, (COOLANT + 8, SPRINT2), 41, 8),
]
