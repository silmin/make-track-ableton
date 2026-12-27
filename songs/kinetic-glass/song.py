"""「Kinetic Glass」: 150 BPM / D メジャー（B マイナー）の疾走・踊れるシーケンス主体 Electronica。

澄んだ空気感と深い低音に、
4 つ打ちの踊れる推進力を組み合わせた、高速シーケンス主体のエレクトロニカ。

特徴:
- 150 BPM に引き上げた軽快な 4 つ打ちキック・滑らかな純サブ（E1〜A1）・裏拍 8 分ベースに、
  生コンガ／ジャンベ（musicradar-percussion を 150 BPM にリスライス）、
  クリーンな生シェイカー／タンバリン／スティック＆グラスタップ、控えめなグリッチトップを噛み合わせる。
- 全体はマリンバ・ハープ・FM ピアノ（VCSL）とガラス質プラック／パルスシーケンスが
  多層的に絡み合って疾走する「シーケンス主体」の構造。
- 特徴的な主旋律（AccentLead）は全編で鳴らし続けず、ドロップ後半やクライマックスなど
  要所の 8 小節に絞って「曲を印象づけるアクセント」として配置する。
- 冒頭 16 小節はベースを温存して空気感とマイクロパーカッションから立ち上げ、
  DJ でつなげるイントロ／アウトロ構成にする。ボーカルチョップなし。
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
    widen,
)

TITLE = "Kinetic Glass"
GRID = Grid(150, bars=128, tail=4)
LIMITER = (6.0, -0.3)  # マスターの Limiter の (ゲイン dB, シーリング dB)
LOOP = (64, 16)  # Live のループ範囲 (開始小節, 小節数)。Drop 2（シーケンス爆発→アクセント主旋律）

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# セクション開始小節（128 小節 + 余韻 4 小節 = 約 3 分 31 秒）
INTRO = 0       # 0–16:   0–8 ベース抜き空気感＋マリンバ／ハープ／クリック、8–16 キック＆パルス始動
GROOVE1 = 16    # 16–32:  裏拍ベース＆純サブ合流。踊れる 4 つ打ちシーケンス・フロア
DROP1 = 32      # 32–48:  32–40 シーケンス全開、40–48 特徴的な主旋律（AccentLead）がアクセントとして登場
BREAK1 = 48     # 48–64:  48–56 浮遊ブレイク（ハープ＋マリンバ＋主旋律エコー）、56–64 ビルド
DROP2 = 64      # 64–88:  64–72 シーケンス全開、72–80 主旋律アクセント、80–88 催眠的シーケンス疾走
BREAK2 = 88     # 88–96:  8 小節の短いプリズム・ブレイク＆ビルド
CLIMAX = 96     # 96–112: 96–104 全シーケンス＋グリッチ全開、104–112 最終主旋律アクセント
OUTRO = 112     # 112–128: 112–120 DJ つなぎしろ、120–128 ベース抜きシマーで余韻へ

SECTIONS = [
    ("Glass Dawn", INTRO, 16),
    ("Kinetic Floor", GROOVE1, 16),
    ("Refraction 1", DROP1, 16),
    ("Suspended", BREAK1, 16),
    ("Kinetic Rush", DROP2, 24),
    ("Prism", BREAK2, 8),
    ("Kinetic Glass", CLIMAX, 16),
    ("Dissolve", OUTRO, 16),
    ("End", BARS, TAIL),
]

KICK_BARS = set(bars((INTRO + 8, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO + 8)))
HALF_KICK_BARS = set(bars((BREAK2, BREAK2 + 4)))
BASS_BARS = set(bars((GROOVE1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO + 8)))
DROP_BARS = set(bars((DROP1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO)))

# フレーズ区切りの「抜き」（16 分単位で音を切り、余韻・フィルだけ残す）
HOLES = {
    INTRO + 15: 14,
    GROOVE1 + 15: 12,
    DROP1 + 15: 14,
    BREAK1 + 15: 12,
    DROP2 + 7: 14,
    DROP2 + 23: 14,
    BREAK2 + 7: 12,
    CLIMAX + 15: 14,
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


# ================================================================ 和声・ルート進行（D メジャー / B マイナー）
# 4 小節循環: Gmaj9 → Aadd9 → Dmaj9/F# → Em9（低音ルート G1(31), A1(33), F#1(30), E1(28)）
# リフト区間（Drop1 後半・Drop2 中盤・Climax 後半）: Gmaj9 → Aadd9 → Bm9/F# → Em9(or F#m11)
# 低音高さの中央が F#1〜G1（MIDI 30〜31）に自然に収まり、sub (41–55 Hz) が深く鳴る。


def is_lift(bar: int) -> bool:
    return bar in bars((DROP1 + 8, BREAK1), (DROP2 + 8, DROP2 + 16), (CLIMAX + 8, OUTRO))


def bass_root(bar: int) -> int:
    m4 = bar % 4
    if is_lift(bar):
        return [31, 33, 30, 28][m4] if bar % 8 < 4 else [31, 33, 30, 30][m4]
    return [31, 33, 30, 28][m4]


def chord_notes(bar: int) -> list[int]:
    """濁りのない開いた 9th / add9 ボイシング（短 2 度の密集なし・D メジャーのファ#・ド#を含む）。"""
    m4 = bar % 4
    if is_lift(bar) and bar % 8 >= 4:
        return [
            [55, 62, 66, 69, 71],  # Gmaj9: G3 D4 F#4 A4 B4
            [57, 64, 69, 71, 73],  # Aadd9: A3 E4 A4 B4 C#5
            [59, 66, 69, 73, 74],  # Bm9:   B3 F#4 A4 C#5 D5
            [54, 61, 64, 69, 71],  # F#m11: F#3 C#4 E4 A4 B4
        ][m4]
    return [
        [55, 62, 66, 69, 71],  # Gmaj9:    G3 D4 F#4 A4 B4
        [57, 64, 69, 71, 73],  # Aadd9:    A3 E4 A4 B4 C#5
        [54, 62, 66, 69, 73],  # Dmaj9/F#: F#3 D4 F#4 A4 C#5
        [52, 59, 62, 66, 67],  # Em9:      E3 B3 D4 F#4 G4
    ][m4]


# ================================================================ キック配置とサイドチェイン

KICK_BEATS = (
    [b * 4 + q for b in sorted(KICK_BARS) for q in range(4) if q * 4 < hole(b)]
    + [b * 4 + q for b in sorted(HALF_KICK_BARS) for q in (0, 2)]
)


def sidechain(depth: float, release: float = 0.50) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ 1. 踊れる 140 BPM ドラム＆ベース核


def dance_kick() -> np.ndarray:
    """140 BPM エレクトロニカ用の温かく深い 4 つ打ちキック（47 Hz 基音＋木質な丸みのあるアタック）。"""
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    freq = 47.0 + 175.0 * np.exp(-t / 0.017) + 920.0 * np.exp(-t / 0.0022)
    env = np.minimum(1.0, t / 0.0007) * np.exp(-t / 0.088)
    tail_cut = np.where(t > 0.16, np.exp(-(t - 0.16) / 0.018), 1.0)
    hit = saturate(sine(freq, n) * env * tail_cut, 1.48)
    hit = bell(hit, 320.0, -5.0, 0.9)
    hit = bell(hit, 2200.0, 0.8, 1.2)
    hit = fade(hp(hit, 28.0), 0.0003, 0.018)
    hit = soft_clip(hit, 0.60 * max(float(np.abs(hit).max()), 1e-6))

    soft_hit = lp(hit, 220.0, order=3) * 0.76

    out = np.zeros(N)
    for b in sorted(KICK_BARS):
        h = hole(b)
        lv = db(-2.0) if b < GROOVE1 else (db(-1.5) if b >= OUTRO else 1.0)
        k_src = soft_hit if b < GROOVE1 else hit
        for q in range(4):
            if q * 4 < h:
                add(out, k_src, b * BAR + q * BEAT, lv)
    for b in sorted(HALF_KICK_BARS):
        for q in (0, 2):
            add(out, soft_hit, b * BAR + q * BEAT, 0.75)
    return stereo(out)


def pure_sub() -> np.ndarray:
    """E1〜A1（41.2〜55.0 Hz）を滑らかに支えるモノラル純サブ。キックに綺麗にサイドチェインする。"""
    x = np.zeros(N)
    for b in sorted(BASS_BARS):
        f_sub = midi_hz(bass_root(b))
        seg = saturate(sine(f_sub, BAR, 0.0) * 0.94, 1.55)
        lv = 0.72 if b >= OUTRO else 1.0
        add(x, fade(seg, 0.005, 0.008), b * BAR, lv)
    x *= gap()[:, 0]
    x = hp(lp(x, 92.0, order=3), 28.0)
    x *= pump(N, BEAT, KICK_BEATS, 0.92, release=0.54, curve=1.5)
    return stereo(x)


def off_bass() -> np.ndarray:
    """16 分で過剰に刻まない、踊れる裏拍 8 分エレクトロニカベース（pos 2, 6, 10, 14＋小節末ピックアップ）。"""

    def bass_note(freq: float, length: int, vel: float, bright: float) -> np.ndarray:
        n = length
        t = np.arange(n) / SR
        x = saw(freq, n, 0.0) * 0.65 + square(freq, n, 0.0, pw=0.42) * 0.35 + sine(freq * 2.0, n, 0.0) * 0.18
        fc = 160.0 + (950.0 * bright * vel) * np.exp(-t / 0.068)
        x = svf(x, fc, q=0.95, poles=4)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t / 0.16)
        env = np.minimum(env, np.linspace(1.0, 0.0, n) * 5.0)
        return saturate(x * env * vel, 1.45)

    out = np.zeros(N)
    note_n = int(S16 * 2.1)
    for b in sorted(BASS_BARS):
        r = bass_root(b) + 12  # サブの 1 オクターブ上（E2〜A2: 82〜110 Hz）で抜け良く跳ねる
        f0 = midi_hz(r)
        f5 = midi_hz(r + 7)
        h = hole(b)
        lv = 0.72 if b >= OUTRO else (0.88 if b < DROP1 else 1.0)
        bright = 0.72 if b >= OUTRO else (0.90 if b < DROP1 else 1.12)
        for q, pos in enumerate((2, 6, 10, 14)):
            if pos < h:
                jump = (b % 4 == 3 and q == 3 and b in DROP_BARS)
                f = f5 if jump else f0
                v = lv * (0.78 if jump else 1.0)
                add(out, bass_note(f, note_n, v, bright), b * BAR + pos * S16)
        # 4 小節目末尾だけさりげない 16 分ピックアップ（1 発のみ）
        if b % 4 == 3 and b in DROP_BARS and 15 < h:
            add(out, bass_note(f0, int(S16 * 0.95), lv * 0.52, bright * 0.85), b * BAR + 15 * S16)

    out = hp(lp(out, 780.0, order=2), 70.0)
    out = bell(out, 145.0, 1.5, 0.9)
    out = bell(out, 400.0, -4.0, 0.9)
    out = soft_clip(out, 0.36 * max(float(np.abs(out).max()), 1e-6))
    return stereo(out)


def clap_rim() -> np.ndarray:
    """2 拍・4 拍を締める 909 クラップ＋有機的なリムショット（エレクトロニカの軽快なノリ）。"""
    clp = fade(hp(load("One Shots/Drums/Clap/Clap 909.aif")[: int(0.16 * SR)], 340.0), 0, 0.045)
    rim = fade(hp(load("One Shots/Drums/Rim/Rimshot Serendipity of Surprise.wav")[: int(0.14 * SR)], 420.0), 0, 0.035)
    r808 = fade(hp(load("packs/musicradar-808/musicradar-808-samples/Hits/Rimshot [RS]/E808_RS-01.wav")[: int(0.10 * SR)], 450.0), 0, 0.03)

    main_hit = np.zeros((int(0.18 * SR), 2))
    add(main_hit, clp, 0, 0.72)
    add(main_hit, rim, 0, 0.58)

    out = np.zeros((N, 2))
    for b in bars((GROOVE1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO + 8)):
        h = hole(b)
        for q in (1, 3):
            if q * 4 < h:
                add(out, main_hit, b * BAR + q * BEAT)
        # 2 小節に 1 回だけ軽やかなゴーストリム（裏拍の推進力）
        if b % 2 == 1 and 14 < h:
            add(out, pan(mono(r808), 0.22), b * BAR + 14 * S16, 0.32)

    out *= gap()
    wet = reverb(out, rt60=0.85, predelay=0.012, bright=0.60, lowcut=650.0, seed=31)
    out = hp(out + wet * db(-12.0), 320.0)
    return soft_clip(out, 0.52 * max(float(np.abs(out).max()), 1e-6))


def clean_hats() -> np.ndarray:
    """素直で揺るがない 808 クローズ／オープンハット（ピンポンや Haas 遅延なし・区間内は一定音量）。"""
    rng = np.random.default_rng(901)
    ch = fade(hp(load("packs/musicradar-808/musicradar-808-samples/Hits/Closed Hi Hat [CH]/E808_CH-01.wav")[: int(0.048 * SR)], 3000.0), 0, 0.018)
    oh = fade(hp(load("packs/musicradar-808/musicradar-808-samples/Hits/Open Hi Hat [OH]/E808_OH-04.wav")[: int(0.125 * SR)], 3200.0), 0, 0.048)

    loop_ch = np.zeros((4 * BAR, 2))
    loop_oh = np.zeros((4 * BAR, 2))
    vel_c = [0.70, 0.28, 0.46, 0.34]
    for i in range(64):
        v = vel_c[i % 4] * rng.uniform(0.94, 1.06)
        add(loop_ch, pan(mono(ch), 0.12), i * S16, v)
        if i % 4 == 2:
            add(loop_oh, pan(mono(oh), -0.08), i * S16, 0.85 * rng.uniform(0.95, 1.05))

    out = place(split(loop_ch), bars((INTRO + 8, BREAK1), (BREAK1 + 8, BREAK2), (BREAK2 + 4, OUTRO + 8)))
    out += place(split(loop_oh), bars((GROOVE1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO + 4)))
    out *= gap()
    level = automate([
        (0, 0.0), (7.99, 0.0), (8, 0.78), (15.99, 0.78), (16, 1.0), (47.99, 1.0),
        (48, 0.0), (55.99, 0.0), (56, 0.45), (63.99, 0.85), (64, 1.0), (87.99, 1.0),
        (88, 0.0), (91.99, 0.0), (92, 0.55), (95.99, 0.88), (96, 1.0), (111.99, 1.0),
        (112, 0.82), (119.99, 0.82), (120, 0.0), (BARS + TAIL, 0.0),
    ])
    out = hp(out * level[:, None], 2800.0)
    out = soft_clip(out, 0.52 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10000.0, 1.8)


def shaker_perc() -> np.ndarray:
    """クリーンな生シェイカー・タンバリン・ウッドスティック＆グラスタップによる軽快なマイクロパーカッション。
    ブチブチ／ブリブリ系の電子ノイズやグリッチ破裂音を排し、空気感と粒立ちだけで推進力を出す。"""
    rng = np.random.default_rng(912)
    shk_s = fade(hp(load("One Shots/Drums/Shaker/Shaker Short.aif")[: int(0.065 * SR)], 2600.0), 0.001, 0.025)
    shk_a = fade(hp(load("One Shots/Drums/Shaker/Shaker Acoustic Step 3.aif")[: int(0.085 * SR)], 2400.0), 0.001, 0.032)
    tamb = fade(hp(load("One Shots/Drums/Tambourine/Tamb Short And Solid.wav")[: int(0.075 * SR)], 3200.0), 0.001, 0.028)
    stick = fade(hp(load("One Shots/Drums/Misc Percussion/Perc Stick LDre 1.wav")[: int(0.075 * SR)], 900.0), 0.0, 0.025)
    glass = fade(hp(load("One Shots/Drums/Misc Percussion/Perc Glass Low.aif")[: int(0.11 * SR)], 1100.0), 0.0, 0.038)

    loop_base = np.zeros((4 * BAR, 2))
    loop_drop = np.zeros((4 * BAR, 2))
    vel_shk = [0.76, 0.34, 0.56, 0.42]
    for i in range(64):
        v = vel_shk[i % 4] * rng.uniform(0.93, 1.07)
        src = shk_a if i % 4 == 0 else shk_s
        add(loop_base, pan(mono(src), 0.16), i * S16, v * 0.85)
        add(loop_drop, pan(mono(src), 0.16), i * S16, v)
        # 控えめなウッドスティック＆グラスタップで繊細なリズムの表情を足す
        step = i % 16
        if step in (3, 11):
            add(loop_base, pan(mono(stick), -0.28), i * S16, 0.36 * rng.uniform(0.92, 1.08))
            add(loop_drop, pan(mono(stick), -0.28), i * S16, 0.44 * rng.uniform(0.92, 1.08))
        if step in (6, 14) and (i // 16) % 2 == 1:
            add(loop_base, pan(mono(glass), 0.30), i * S16, 0.34)
            add(loop_drop, pan(mono(glass), 0.30), i * S16, 0.42)
        if step in (2, 6, 10, 14):
            add(loop_drop, pan(mono(tamb), -0.18), i * S16, 0.46 * rng.uniform(0.94, 1.06))

    out = place(split(loop_base), bars((INTRO, DROP1), (BREAK1, DROP2), (BREAK2, CLIMAX), (OUTRO, BARS)))
    out += place(split(loop_drop), bars((DROP1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO)))
    out *= gap()
    out = out * sidechain(0.28, 0.36)
    wet = reverb(out, rt60=0.85, predelay=0.012, bright=0.62, lowcut=1400.0, seed=42)
    out = hp(out + wet * db(-14.0), 1000.0)
    out = soft_clip(out, 0.46 * max(float(np.abs(out).max()), 1e-6))
    return shelf(out, 10000.0, -2.2)


def org_perc() -> np.ndarray:
    """musicradar-percussion の生コンガ＆ジャンベループ（140→150 BPM リスライス）。
    常時鳴らさず 4 小節に 1 回（1/4 頻度: 各フレーズ 4 小節目）のターンアラウンド・アクセントとして配置し、
    ガラス質なエレクトロニカの質感を損なわずに有機的な跳ねを添える。"""
    src_bar = round(4 * 60.0 / 140.0 * SR)

    def load_1bar(rel_path: str, p: float) -> np.ndarray:
        raw = load(f"packs/musicradar-percussion/musicradar-percussion-samples/{rel_path}", trim_db=None)
        src = np.zeros((src_bar, 2))
        n = min(len(raw), src_bar)
        src[:n] = pan(mono(raw)[:n], p)
        y = reslice(src, 1, BAR)
        return hp(fade(y, 0.002, 0.006), 280.0)

    djembe_pair = [
        load_1bar("Djembe/Djembe_loop16(140BPM).wav", -0.26),
        load_1bar("Djembe/Djembe_loop17(140BPM).wav", -0.22),
    ]
    conga_pair = [
        load_1bar("Conga/Conga_Loop04(140BPM).wav", 0.28),
        load_1bar("Conga/Conga_Loop01(140BPM).wav", 0.24) * 0.72,
    ]

    # 4 小節ごとの 4 小節目（b % 4 == 3）のみに絞った 1/4 頻度アクセント
    accent_bars_all = [b for b in bars((GROOVE1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO + 8)) if b % 4 == 3]
    accent_bars_drop = [b for b in bars((DROP1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO)) if b % 4 == 3]

    out = place(djembe_pair, accent_bars_all) * 0.85
    out += place(conga_pair, accent_bars_drop) * 0.78
    out *= gap()
    out = out * sidechain(0.42, 0.42)
    wet = reverb(out, rt60=0.80, predelay=0.012, bright=0.55, lowcut=550.0, seed=43)
    out = hp(out + wet * db(-13.5), 420.0)
    return soft_clip(out, 0.42 * max(float(np.abs(out).max()), 1e-6))


def glitch_top() -> np.ndarray:
    """ドロップとクライマックスの高域に細かな電子スパークを添えるグリッチパーカッション（140→150 BPM リスライス）。"""
    src_bar = round(4 * 60.0 / 140.0 * SR)

    def load_1bar(name: str) -> np.ndarray:
        raw = load(f"packs/musicradar-glitch-drums/musicradar-glitch-drums-samples/140bpm/{name}", trim_db=None)
        src = np.zeros((src_bar, 2))
        n = min(len(raw), src_bar)
        src[:n] = raw[:n]
        y = reslice(src, 1, BAR)
        return hp(fade(y, 0.001, 0.003), 2400.0)

    gp = [load_1bar("GD_BeatProcA_140-01.wav"), load_1bar("GD_BeatProcH_140-01.wav")]
    out = place(gp, bars((DROP1, BREAK1), (DROP2, BREAK2), (CLIMAX, OUTRO)))
    out *= gap()
    out = widen(hp(out, 2400.0), 1.4, above=2600.0)
    return soft_clip(out, 0.46 * max(float(np.abs(out).max()), 1e-6))


def snr_fills() -> np.ndarray:
    """セクション切替の控えめで小気味よいスネア／リム・フィル（ピークはキックより十分に低く保つ）。"""
    sn = fade(hp(load("One Shots/Drums/Snare/Snare 909 Hard 1.wav")[: int(0.13 * SR)], 340.0), 0, 0.045)
    out = np.zeros((N, 2))

    def roll(bar: int, positions: list[float], pitch_max: float = 3.5) -> None:
        for k, pos in enumerate(positions):
            p = k / max(1, len(positions) - 1)
            add(out, repitch(sn, pitch_max * p), bar * BAR + int(pos * S16), 0.30 + 0.55 * p)

    # Break 1 後半の 4 小節ビルド
    for rel in range(4):
        div = [4, 8, 8, 16][rel]
        count = div if rel < 3 else 12
        for i in range(count):
            pos = rel * 16 + i * 16 / div
            prog = pos / 60.0
            add(out, repitch(sn, 5.0 * prog**2), (BREAK1 + 12) * BAR + int(pos * S16), 0.22 + 0.65 * prog**1.4)

    for b in (15, 31, 47, 71, 87, 95, 111):
        roll(b, [12, 13, 14, 15], 3.5)

    wet = reverb(out, rt60=0.95, predelay=0.012, bright=0.58, lowcut=550.0, seed=32)
    out = hp(out + wet * db(-12.0), 300.0)
    return soft_clip(out, 0.55 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ 2. 多層シーケンス群（曲の主役）


def marimba_seq() -> np.ndarray:
    """VCSL マリンバ（c4=72）による温かく木質な 8 分＋16 分ポリリズム・シーケンス。"""
    folder = "packs/vcsl/Idiophones/Struck Idiophones/Marimba"
    # 16 分の格子上で 8 分中心＋要所の 16 分跳ね（3-3-2＋16分返しの気持ちいい反復）
    pat_a = [
        (0, 0.92), (3, 0.72), (6, 0.85), (8, 0.78),
        (10, 0.88), (12, 0.70), (14, 0.86), (15, 0.52),
    ]
    pat_b = [
        (0, 0.94), (2, 0.66), (5, 0.80), (6, 0.62),
        (8, 0.88), (10, 0.76), (12, 0.82), (14, 0.86),
    ]
    note_idx = [0, 2, 4, 3, 1, 4, 2, 3]

    out = np.zeros((N, 2))
    note_len = int(S16 * 2.4)
    for b in range(BARS):
        if b >= OUTRO + 12:
            continue
        notes = [m + 12 for m in chord_notes(b)]  # 明るく抜ける中〜高音域
        pat = pat_b if b % 2 == 1 else pat_a
        h = hole(b)
        for k, (pos, vel) in enumerate(pat):
            if pos >= h:
                continue
            m = notes[note_idx[k] % len(notes)]
            x = sampled(folder, m, c4=72)[:note_len]
            x = fade(x, 0.0, min(0.06, len(x) / SR * 0.4)) * vel
            p = -0.38 if k % 2 == 0 else 0.34
            add(out, pan(mono(x), p), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 360.0)
    out = out * sidechain(0.30, 0.42)
    out = out + delay(out, 3 * S16 / SR, 0.34, 4200.0, repeats=5) * db(-10.0)
    wet = reverb(out, rt60=1.4, predelay=0.015, bright=0.58, lowcut=500.0, seed=33)
    out = widen(out + wet * db(-11.5), 1.65, above=450.0)
    return soft_clip(out, 0.36 * max(float(np.abs(out).max()), 1e-6))


def harp_arp() -> np.ndarray:
    """VCSL コンサートハープ（c4=60）の透明感あふれるアルペジオ。空気感と煌めきを運ぶ。"""
    folder = "packs/vcsl/Chordophones/Composite Chordophones/Concert Harp"
    # 8 分中心の流麗な上下アルペジオ（他シーケンスの 16 分と噛み合い、過密にならない）
    steps = [
        (0, 0, 0.88), (2, 1, 0.68), (4, 2, 0.82), (6, 3, 0.66),
        (8, 4, 0.84), (10, 3, 0.78), (12, 2, 0.74), (14, 1, 0.72),
    ]
    out = np.zeros((N, 2))
    note_len = int(S16 * 3.0)
    for b in bars((INTRO, GROOVE1), (DROP1, DROP2 + 16), (BREAK2, OUTRO), (OUTRO + 8, BARS)):
        notes = [m + 12 for m in chord_notes(b)]
        h = hole(b)
        for pos, idx, vel in steps:
            if pos >= h:
                continue
            m = notes[idx % len(notes)]
            x = sampled(folder, m, c4=60)[:note_len]
            x = fade(x, 0.0, min(0.08, len(x) / SR * 0.45)) * vel
            p = 0.46 if pos % 4 == 0 else -0.44
            add(out, pan(mono(x), p), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 420.0)
    out = out * sidechain(0.32, 0.42)
    out = out + delay(out, 3 * S16 / SR, 0.36, 4800.0, repeats=5) * db(-10.5)
    wet = reverb(out, rt60=1.8, predelay=0.018, bright=0.62, lowcut=550.0, seed=34)
    out = widen(out + wet * db(-10.5), 1.85, above=500.0)
    return soft_clip(out, 0.30 * max(float(np.abs(out).max()), 1e-6))


def glass_pluck() -> np.ndarray:
    """タイトル「Kinetic Glass」を象徴する、ガラス質 FM プラックの応答シーケンス。
    高 Q のみょんみょんを排し、拍頭（pos 0, 4, 8, 12）で澄んだ響きを返す。"""
    rng = np.random.default_rng(904)
    pat = [
        (0, 4, 0.88), (4, 2, 0.78), (8, 3, 0.84), (12, 4, 0.86),
    ]

    def hit(midi: int, vel: float, p: float) -> np.ndarray:
        n = int(S16 * 2.0)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        # 2:1＋3:1 の澄んだガラス FM 倍音
        mod = 1.6 * np.exp(-t / 0.024) * np.sin(2 * np.pi * f * 2.0 * t)
        mod += 0.55 * np.exp(-t / 0.012) * np.sin(2 * np.pi * f * 3.0 * t)
        x = np.sin(2 * np.pi * f * t + mod) * 0.78 + np.sin(2 * np.pi * f * 2.0 * t) * 0.22 * np.exp(-t / 0.045)
        x *= np.minimum(1.0, t / 0.0018) * np.exp(-t / 0.095) * vel
        return pan(x, p)

    out = np.zeros((N, 2))
    for b in bars((GROOVE1, BREAK1), (BREAK1 + 8, BREAK2), (CLIMAX, OUTRO + 8)):
        notes = [m + 12 for m in chord_notes(b)]
        h = hole(b)
        for pos, idx, vel in pat:
            if pos >= h:
                continue
            m = notes[idx % len(notes)]
            if b in bars((CLIMAX, OUTRO)) and pos in (0, 6, 10):
                add(out, hit(m + 12, vel * 0.45, rng.uniform(-0.65, 0.65)), b * BAR + pos * S16)
            add(out, hit(m, vel, rng.uniform(-0.68, 0.68)), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 550.0)
    out = out * sidechain(0.35, 0.40)
    out = out + delay(out, 3 * S16 / SR, 0.36, 5600.0, repeats=5) * db(-10.0)
    wet = reverb(out, rt60=1.6, predelay=0.016, bright=0.65, lowcut=650.0, seed=35)
    out = widen(out + wet * db(-11.5), 1.9, above=600.0)
    return soft_clip(out, 0.28 * max(float(np.abs(out).max()), 1e-6))


def pulse_seq() -> np.ndarray:
    """クールでタイトな電子 8 分＋シンコペーション 16 分シーケンサー（Q=1.0 の素直なアナログプラック）。
    有機楽器の後ろで小気味よい疾走パルスを刻み、踊れる推進力を支える。"""
    rng = np.random.default_rng(905)
    # 8 分の跳ねを軸に小節後半だけ 16 分を 1 つ噛み合わせる、抜けの良いエレクトロニカ・シーケンス
    pat = [
        (0, 0, 1.0), (2, 1, 0.76), (4, 2, 0.82), (6, 3, 0.86),
        (8, 0, 0.94), (10, 2, 0.80), (11, 3, 0.72), (14, 4, 0.86),
    ]

    def pluck(midi: int, vel: float) -> np.ndarray:
        n = int(S16 * 1.90)
        t = np.arange(n) / SR
        f = midi_hz(midi)
        x = supersaw(f, n, rng, 9.0, 0.72) * 0.62 + stereo(square(f, n, 0.0, pw=0.28)) * 0.38
        fc = 420.0 + 3400.0 * vel * np.exp(-t / 0.048)
        x = svf(x, fc, q=1.0, poles=4)
        env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.075)
        return saturate(x * (env * vel)[:, None], 1.32)

    out = np.zeros((N, 2))
    for b in range(BARS):
        if b < INTRO + 8 or b >= OUTRO + 8:
            continue
        notes = chord_notes(b)
        h = hole(b)
        for pos, idx, vel in pat:
            if pos >= h:
                continue
            m = notes[idx % len(notes)]
            add(out, pluck(m, vel), b * BAR + pos * S16)

    cutoff = automate([
        (8, 900), (16, 2600), (32, 5200), (48, 1200), (56, 1600), (63.5, 5800),
        (64, 5500), (88, 1400), (95.5, 5800), (96, 6500), (112, 2600), (120, 800), (BARS + TAIL, 600),
    ], log=True)
    out = svf(out, cutoff, q=0.92)
    out *= gap()
    out = hp(out, 360.0) * sidechain(0.50, 0.44)
    out = widen(out, 2.0, above=420.0)
    out = out + delay(out, 3 * S16 / SR, 0.32, 4200.0, repeats=5) * db(-11.0)
    return soft_clip(out, 0.32 * max(float(np.abs(out).max()), 1e-6))


def fm_piano_chords() -> np.ndarray:
    """VCSL FM ピアノ（c4=60）の透明感あるリズミカル和音スタブ（付点 8 分の踊れるシンコペーション）。"""
    folder = "packs/vcsl/Electrophones/TX81Z/FM Piano"
    hits = [(0, 0.90), (3, 0.72), (6, 0.84), (10, 0.78), (12, 0.65)]
    out = np.zeros((N, 2))
    note_len = int(S16 * 3.0)
    for b in bars((GROOVE1, OUTRO)):
        notes = chord_notes(b)[:4]
        h = hole(b)
        for pos, vel in hits:
            if pos >= h:
                continue
            seg = np.zeros((note_len, 2))
            for k, m in enumerate(notes):
                x = sampled(folder, m, c4=60)[:note_len]
                x = fade(x, 0.0, min(0.09, len(x) / SR * 0.45)) * vel * 0.42
                add(seg, pan(mono(x), -0.45 + 0.30 * k), 0)
            add(out, seg, b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 380.0)
    out = out * sidechain(0.45, 0.42)
    wet = reverb(out, rt60=1.6, predelay=0.018, bright=0.58, lowcut=500.0, seed=36)
    out = widen(out + wet * db(-11.0), 1.9, above=450.0)
    return soft_clip(out, 0.34 * max(float(np.abs(out).max()), 1e-6))


def chord_gate() -> np.ndarray:
    """ドロップとクライマックスにワイドな踊れる広がりを足す、サイドチェインで呼吸するシマー和音。"""
    rng = np.random.default_rng(907)
    g_pat = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    g_bar = np.zeros(BAR)
    for i, on in enumerate(g_pat):
        if on:
            a = i * S16
            z = a + int(S16 * 3.6)
            t = np.arange(z - a) / SR
            g_bar[a:z] = np.minimum(1.0, t / 0.025) * np.exp(-t / 0.28)

    out = np.zeros((N, 2))
    for b in sorted(DROP_BARS):
        seg = np.zeros((BAR, 2))
        for m in chord_notes(b)[:4]:
            f = midi_hz(m)
            x = supersaw(f, BAR, rng, 18.0, 1.0) * 0.42
            x[:, 0] += supersaw(f, BAR, rng, 21.0, 0.0)[:, 0] * 0.72
            x[:, 1] += supersaw(f, BAR, rng, 15.0, 0.0)[:, 1] * 0.72
            seg += x
        seg *= g_bar[:, None]
        add(out, seg, b * BAR)

    out *= gap()
    out = svf(hp(out, 420.0), 3800.0, q=0.85, poles=4)
    out = out * sidechain(0.62, 0.45)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.56, lowcut=520.0, seed=37)
    out = widen(out + wet * db(-10.5), 2.3, above=450.0)
    return soft_clip(out, 0.28 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ 3. 曲を印象づける主旋律アクセント


def accent_lead() -> np.ndarray:
    """曲を印象づける『アクセント』としての特徴的な主旋律。
    全編で鳴らし続けず、Drop 1 後半（40–48）、Break 1 の静かな予兆（50–54）、
    Drop 2 中盤（72–80）、Climax 後半（104–112）の要所だけに登場する。
    休符とアーチ状の着地を持つ、鼻歌で追える澄んだクリスタル・リード。"""
    rng = np.random.default_rng(908)
    vibe_folder = "packs/vcsl/Idiophones/Struck Idiophones/Vibraphone/Hard Mallets"

    # (開始 16 分位置, MIDI ノート, 長さ 16 分数, ベロシティ)
    # D メジャー（F#・C#・G を自然に活かし、和風ペンタ・短 2 度密集・不気味なポルタメントを避ける）
    phrase_4 = [
        # Bar 0 (Gmaj9): 明るく駆け降りて着地するフック頭
        [(0, 78, 2.0, 1.0), (2, 81, 1.5, 0.88), (4, 78, 1.5, 0.82), (6, 74, 2.0, 0.92),
         (10, 76, 1.5, 0.85), (12, 74, 2.0, 0.78)],
        # Bar 1 (Aadd9): 少し上がって呼吸する応答フレーズ
        [(0, 73, 2.0, 0.92), (2, 76, 1.5, 0.86), (4, 81, 2.0, 0.96), (6, 78, 2.0, 0.88),
         (10, 76, 2.5, 0.82)],
        # Bar 2 (Dmaj9/F# or Bm9): 高みに抜ける印象的なモチーフ
        [(0, 78, 1.5, 0.96), (2, 81, 1.5, 0.92), (4, 85, 2.0, 1.0), (6, 81, 1.5, 0.88),
         (8, 78, 1.5, 0.84), (10, 76, 2.0, 0.90), (13, 74, 2.0, 0.78)],
        # Bar 3 (Em9 or F#m11): 軽やかに降りて余白を残す着地
        [(0, 76, 2.0, 0.94), (3, 74, 2.0, 0.88), (6, 73, 2.0, 0.86), (8, 74, 3.0, 0.92)],
    ]

    def lead_note(midi: int, length_s16: float, vel: float) -> np.ndarray:
        n = int(S16 * (length_s16 + 0.6))
        t = np.arange(n) / SR
        f = midi_hz(midi)
        # 澄んだガラス系シンセリード＋硬質ビブラフォン倍音アタック（ポルタメントや不気味な揺れなし）
        body = supersaw(f, n, rng, 11.0, 0.65) * 0.42
        body += stereo(square(f, n, 0.0, pw=0.35)) * 0.28
        bell_att = np.sin(2 * np.pi * f * t + 1.4 * np.exp(-t / 0.020) * np.sin(2 * np.pi * f * 2.0 * t))
        body += stereo(bell_att) * 0.45
        fc = 1800.0 + 5200.0 * vel * np.exp(-t / 0.055)
        body = svf(body, fc, q=1.0)
        hold = max(0.02, (length_s16 * S16) / SR)
        env = adsr(n, int(hold * SR), 0.004, 0.08, 0.52, 0.09)
        seg = body * (env * vel)[:, None]
        # ごく薄く VCSL ビブラフォン（c4=72）を重ねて有機的な輝きを足す
        vb = sampled(vibe_folder, midi, c4=72)[:n]
        vb = fade(vb, 0.0, min(0.08, len(vb) / SR * 0.45)) * vel * 0.26
        add(seg, vb, 0)
        return seg

    out = np.zeros((N, 2))
    # アクセント区間のみ鳴らす（全編の約 22% のみ＝曲の印象づけに徹する）
    accent_spans = [
        (DROP1 + 8, BREAK1, 1.0),       # Drop 1 後半 8 小節
        (BREAK1 + 2, BREAK1 + 6, 0.62), # Break 1 の静かな 4 小節エコー
        (DROP2 + 8, DROP2 + 16, 1.0),   # Drop 2 中盤 8 小節
        (CLIMAX + 8, OUTRO, 1.05),      # Final Climax 後半 8 小節
    ]
    for a, z, gain in accent_spans:
        for b in range(a, z):
            h = hole(b)
            for pos, midi, dur, vel in phrase_4[(b - a) % 4]:
                if pos < h:
                    add(out, lead_note(midi, dur, vel * gain), b * BAR + pos * S16)

    out *= gap()
    out = hp(out, 480.0)
    out = out * sidechain(0.28, 0.38)
    out = out + delay(out, 3 * S16 / SR, 0.36, 5200.0, repeats=5) * db(-10.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.64, lowcut=600.0, seed=38)
    out = widen(out + wet * db(-10.5), 1.85, above=550.0)
    return soft_clip(out, 0.30 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ 4. 空気感パッド＆クリーン FX


def air_pad() -> np.ndarray:
    """冒頭・ブレイク・アウトロに透明な奥行きを作るシマー・エレクトロニカパッド。"""
    rng = np.random.default_rng(909)
    n = BAR + int(0.5 * SR)
    env = adsr(n, BAR, 0.35, 0.6, 0.85, 0.35)[:, None]
    out = np.zeros((N, 2))
    for b in bars((INTRO, GROOVE1), (BREAK1, DROP2), (BREAK2, CLIMAX), (OUTRO, BARS)):
        seg = np.zeros((n, 2))
        for m in chord_notes(b)[:4]:
            f = midi_hz(m)
            seg += (pan(saw(f * 0.996, n, rng.random()), -0.78) + pan(saw(f * 1.004, n, rng.random()), 0.78)) * env
        add(out, seg, b * BAR)
    # 末尾の余韻コード（Dmaj9）
    end_n = 3 * BAR
    end_env = adsr(end_n, int(1.3 * BAR), 0.25, 0.8, 0.8, 1.3)[:, None]
    for m in (54, 62, 66, 69):
        f = midi_hz(m)
        add(out, (pan(saw(f * 0.996, end_n, rng.random()), -0.78) + pan(saw(f * 1.004, end_n, rng.random()), 0.78)) * end_env, BARS * BAR)

    cutoff = automate([
        (0, 950), (8, 1800), (16, 1200), (48, 1600), (63.5, 3600), (64, 1200),
        (88, 1800), (95.5, 3800), (96, 1200), (112, 1600), (128, 750), (BARS + TAIL, 450),
    ], log=True)
    out = svf(hp(out, 360.0), cutoff, q=0.85, poles=4)
    out = out * sidechain(0.45, 0.45)
    wet = reverb(out, rt60=3.4, predelay=0.025, bright=0.58, lowcut=480.0, seed=39)
    return out * db(-2.5) + wet * db(-6.5)


def sweep_fx() -> np.ndarray:
    """クリーンなノイズライザー／ダウンリフターとソフトクラッシュ（FM 揺れなし・ピーク控えめ）。"""
    crash = hp(load("One Shots/Drums/Cymbal/Crash 909.aif"), 700.0)
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 360.0 * (26.0**p), q=1.5, mode="bp") * 1.4
        x += svf(noise(n, seed + 1), 900.0 * (14.0**p), q=0.8, mode="hp") * 0.22 * p[:, None]
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0.0, 0.012), int(end_bar * BAR) - n)

    def down(start_bar: int, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 8500.0 * (0.04**p), q=1.4, mode="lp")
        x *= ((1.0 - p) ** 2.4)[:, None] * level
        add(out, fade(x, 0.005, 0.0), start_bar * BAR)

    up(GROOVE1, 4, 0.55, 920)
    up(DROP1, 4, 0.72, 922)
    up(DROP2, 7.5, 0.88, 924)
    up(CLIMAX, 4, 0.80, 926)

    for b, lv, seed in ((GROOVE1, 0.55, 930), (DROP1, 0.70, 932), (BREAK1, 0.65, 934),
                        (DROP2, 0.82, 936), (CLIMAX, 0.82, 938), (OUTRO, 0.55, 940)):
        down(b, 4, lv, seed)

    for b, lv in ((GROOVE1, 0.45), (DROP1, 0.72), (DROP2, 0.85), (CLIMAX, 0.85)):
        add(out, crash, b * BAR, lv * 0.40)

    out = hp(out, 360.0)
    wet = reverb(out, rt60=2.2, predelay=0.018, bright=0.60, lowcut=520.0, seed=40)
    return soft_clip(out + wet * db(-10.0), 0.56 * max(float(np.abs(out).max()), 1e-6))


# ================================================================ ミックス

REF_DROP = (DROP2, DROP2 + 8)
REF_LEAD = (DROP2 + 8, DROP2 + 16)

TRACKS = [
    Part("DanceKick", dance_kick, -13.0, REF_DROP, 14, 4),
    Part("PureSub", pure_sub, -17.0, REF_DROP, 9, 4),
    Part("OffBass", off_bass, -17.0, REF_DROP, 22, 4),
    Part("ClapRim", clap_rim, -25.0, REF_DROP, 15, 4),
    Part("CleanHats", clean_hats, -22.0, REF_DROP, 17, 4),
    Part("ShakerPerc", shaker_perc, -22.5, REF_DROP, 16, 4),
    Part("OrgPerc", org_perc, -23.0, (DROP2 + 3, DROP2 + 4), 18, 4),
    Part("GlitchTop", glitch_top, -24.0, REF_DROP, 19, 4),
    Part("SnrFills", snr_fills, -25.5, (BREAK1 + 12, DROP2), 29, 4),
    Part("MarimbaSeq", marimba_seq, -20.0, REF_DROP, 24, 4),
    Part("HarpArp", harp_arp, -20.5, REF_DROP, 20, 4),
    Part("GlassPluck", glass_pluck, -22.5, REF_DROP, 21, 4),
    Part("PulseSeq", pulse_seq, -21.0, REF_DROP, 23, 4),
    Part("FMPnoChrd", fm_piano_chords, -21.0, REF_DROP, 28, 4),
    Part("ChordGate", chord_gate, -20.5, REF_DROP, 11, 8),
    Part("AccentLead", accent_lead, -19.5, REF_LEAD, 12, 4),
    Part("AirPad", air_pad, -25.5, (BREAK1, BREAK1 + 8), 25, 8),
    Part("SweepFX", sweep_fx, -26.5, (BREAK1 + 8, DROP2), 41, 8),
]
