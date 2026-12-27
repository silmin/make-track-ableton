"""「Signal Flare」: 155.8 BPM / G マイナーの hyperflip（drum'n'bass 寄り）。40 小節の試作。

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
    saturate,
    saw,
    shelf,
    shift,
    sine,
    soft_clip,
    square,
    stereo,
    stretch,
    supersaw,
    svf,
)

TITLE = "Signal Flare"
GRID = Grid(155.8, bars=40)
CLIP = (19.5, -0.3)  # マスターのハードクリップの (持ち上げ量 dB, シーリング dB)
LOOP = (16, 16)  # Live のループ範囲 (開始小節, 小節数)。ドロップ

BEAT, S16, BAR, N = GRID.beat, GRID.s16, GRID.bar, GRID.n
BARS, TAIL = GRID.bars, GRID.tail
automate, place, split = GRID.automate, GRID.place, GRID.split

# (名前, 開始小節, 小節数)
SECTIONS = [
    ("Intro", 0, 8),
    ("Break", 8, 4),
    ("Build", 12, 4),
    ("Drop", 16, 16),
    ("Outro", 32, 8),
    ("End", 40, TAIL),
]

DJ = "packs/musicradar-dnb-essentials/D_B Essentials"
GV = "packs/musicradar-glitch-vocals/Glitch Vocals"


class Chord(NamedTuple):
    sub: int  # サブベース
    pad: list[int]  # 和音の 4 音
    arp: list[int]  # プラックのアルペジオ


# コード進行は 1 小節ごとに Gm → E♭ → B♭ → F の繰り返し
CHORDS = [
    Chord(31, [55, 58, 62, 67], [67, 70, 74, 79]),
    Chord(27, [55, 58, 63, 67], [67, 70, 75, 79]),
    Chord(34, [53, 58, 62, 65], [65, 70, 74, 77]),
    Chord(29, [53, 57, 60, 65], [65, 69, 72, 77]),
]

# 4 小節のメロディ: (小節, 16 分位置, 16 分での長さ, MIDI ノート)。16 分 1 つの音を中心に、休符を挟む
MELODY = [
    (0, 0, 2, 74), (0, 2, 1, 70), (0, 4, 1, 69), (0, 5, 1, 70), (0, 6, 1, 74),
    (0, 8, 1, 79), (0, 9, 1, 77), (0, 10, 1, 74), (0, 12, 1, 70), (0, 13, 1, 69), (0, 14, 2, 67),
    (1, 0, 2, 75), (1, 2, 1, 70), (1, 4, 1, 67), (1, 5, 1, 70), (1, 6, 1, 75),
    (1, 8, 1, 77), (1, 9, 1, 75), (1, 10, 1, 74), (1, 12, 2, 70), (1, 14, 1, 67),
    (2, 0, 2, 74), (2, 2, 1, 77), (2, 4, 1, 74), (2, 5, 1, 72), (2, 6, 1, 70),
    (2, 8, 1, 69), (2, 9, 1, 70), (2, 10, 1, 72), (2, 12, 1, 74), (2, 13, 1, 75), (2, 14, 1, 77),
    (3, 0, 2, 72), (3, 2, 1, 69), (3, 4, 1, 65), (3, 5, 1, 69), (3, 6, 1, 72),
    (3, 8, 1, 77), (3, 9, 1, 75), (3, 10, 1, 74), (3, 11, 1, 72), (3, 12, 2, 69),
]

# キックは drum'n'bass の 2 ステップ（1 拍目と 3 拍目の裏）。拍の小数で持つ
KICK_BARS = bars((0, 8), (16, 40))
KICK_BEATS = [b * 4 + q for b in KICK_BARS for q in (0.0, 2.5)]
SNARE_BARS = bars((4, 8), (16, 40))


def sidechain(depth: float, release: float = 0.6) -> np.ndarray:
    return pump(N, BEAT, KICK_BEATS, depth, release)[:, None]


# ================================================================ ドラム


def kick() -> np.ndarray:
    hit = fade(load(f"{DJ}/Drum Hits/Jungle Kick 03.wav")[: int(0.35 * SR)], 0, 0.05)
    body_n = int(0.3 * SR)
    t = np.arange(body_n) / SR
    body = sine(48.0 + 90.0 * np.exp(-t / 0.04), body_n) * np.exp(-t / 0.12)
    layer = hp(mono(hit), 120.0)
    add(layer, body, 0, 0.8)
    layer = fade(hp(layer, 28.0), 0.0003, 0.04)
    out = np.zeros(N)
    for b in KICK_BEATS:
        add(out, layer, int(b * BEAT), 0.85 if b // 4 < 8 or b // 4 >= 32 else 1.0)
    return stereo(out)


def snare() -> np.ndarray:
    hit = fade(load(f"{DJ}/Drum Hits/Jungle Snare 04.wav")[: int(0.3 * SR)], 0, 0.08)
    out = np.zeros((N, 2))
    for b in SNARE_BARS:
        for q in (1, 3):
            add(out, hit, b * BAR + q * BEAT)
    wet = reverb(out, rt60=0.8, predelay=0.01, bright=0.6, lowcut=500.0, seed=11)
    return hp(out + wet * db(-12), 150.0)


def hats() -> np.ndarray:
    rng = np.random.default_rng(2)
    closed = fade(load(f"{DJ}/Drum Hits/Jungle Hat 02.wav")[: int(0.06 * SR)], 0, 0.02)
    loop = np.zeros((BAR, 2))
    velocity = [0.4, 0.2, 0.75, 0.25]
    for i in (0, 2, 4, 6, 8, 10, 12, 14, 15):  # 8 分を中心に、小節の終わりだけ 16 分
        add(loop, closed, i * S16 + int(rng.uniform(0, 0.002) * SR), velocity[i % 4] * rng.uniform(0.85, 1.1))
    out = place([pan(mono(loop), 0.2)], bars((0, 8), (16, 40)))
    return shelf(hp(out, 600.0), 9000.0, 2.0)


def breakbeat() -> np.ndarray:
    """158 BPM のジャングルのブレイクを 16 分に切り直し、低域を削って上に重ねる。"""
    loop = load("packs/musicradar-jungle/musicradar-90s-jungle-samples/158bpm/Jungle_BeatA_158_01.wav",
                trim_db=None)
    loop = loop[: int(round(2 * 4 * 60 / 158 * SR))]
    two = reslice(loop, 2, BAR)
    out = place(split(two), bars((4, 8), (16, 32)))
    level = automate([(0, 0.6), (8, 0.6), (16, 1.0), (32, 1.0)])
    return hp(out, 350.0) * level[:, None]


def fills() -> np.ndarray:
    """ビルドのスネアロールと、フレーズ終わりのフィル。"""
    sn = fade(load(f"{DJ}/Drum Hits/Jungle Snare 07.wav")[: int(0.2 * SR)], 0, 0.06)
    out = np.zeros((N, 2))
    steps = []
    for bar in range(4):  # 4 分 → 8 分 → 16 分 → 32 分
        div = [4, 8, 16, 32][bar]
        count = div if bar < 3 else div * 3 // 4  # 最後の 1 拍は空ける
        steps += [bar * 16 + i * 16 / div for i in range(count)]
    for pos in steps:
        prog = pos / 64.0
        add(out, repitch(sn, 4.0 * prog**2), 12 * BAR + int(pos * S16), 0.25 + 0.75 * prog**1.5)
    for bar, positions in ((7, [12, 13, 14, 15]), (23, [12, 14, 15]), (31, [10, 12, 13, 14, 15])):
        for k, pos in enumerate(positions):
            add(out, sn, bar * BAR + pos * S16, 0.5 + 0.5 * k / (len(positions) - 1))
    wet = reverb(out, rt60=1.1, predelay=0.01, bright=0.55, lowcut=400.0, seed=12)
    return hp(out + wet * db(-12), 160.0)


# ================================================================ ベース

BASS_BARS = bars((0, 8), (16, 40))
# (16 分位置, 16 分での長さ)
BASS_RHYTHM = [(0, 3), (3, 2), (6, 3), (10, 2), (12, 3)]


def sub() -> np.ndarray:
    x = np.zeros(N)
    for b in BASS_BARS:
        f = midi_hz(CHORDS[b % 4].sub)
        for pos, length in BASS_RHYTHM:  # 音の頭で位相を 0 から始める
            n = length * S16
            add(x, fade(sine(f, n), 0.003, 0.006), b * BAR + pos * S16)
    x = saturate(x * 0.9, 1.4)
    x = hp(lp(x, 160.0), 28.0)
    return stereo(x) * sidechain(0.8, 0.35)


def reese() -> np.ndarray:
    """1 オクターブ上で鳴る、デチューンしたノコギリ波 2 本のリースベース。"""
    out = np.zeros((N, 2))
    for b in BASS_BARS:
        f = midi_hz(CHORDS[b % 4].sub + 12)
        for pos, length in BASS_RHYTHM:
            n = length * S16
            t = np.arange(n) / SR
            x = np.stack([saw(f * 0.993, n), saw(f * 1.007, n, 0.5)], axis=1)
            x += stereo(square(f, n, 0.2)) * 0.3
            x = svf(x, 300.0 + 1400.0 * np.exp(-t / 0.08), q=1.2, poles=4)
            add(out, fade(x, 0.002, 0.01), b * BAR + pos * S16)
    out = saturate(hp(out, 90.0), 1.8)
    level = automate([(0, 0.6), (8, 0.6), (16, 1.0), (32, 1.0), (40, 0.6), (44, 0.6)])
    return out * level[:, None] * sidechain(0.5, 0.4)


# ================================================================ 上モノ


def chords() -> np.ndarray:
    """スーパーソウの和音を 16 分の刻みで短く鳴らす。"""
    rng = np.random.default_rng(5)
    hits = [(0, 2), (3, 1), (6, 2), (10, 1), (12, 2)]
    segments = []
    for chord in CHORDS:
        seg = np.zeros((BAR + int(0.1 * SR), 2))
        for pos, length in hits:
            n = length * S16 + int(0.05 * SR)
            env = adsr(n, length * S16, 0.003, 0.08, 0.6, 0.03)[:, None]
            x = np.zeros((n, 2))
            for m in chord.pad:
                x += supersaw(midi_hz(m), n, rng, 24.0, 1.0)
            add(seg, x * env, pos * S16)
        segments.append(seg)
    out = place(segments, bars((12, 32)))
    cutoff = automate([(0, 500), (12, 500), (15.75, 6000), (16, 12000), (32, 12000)], log=True)
    level = automate([(0, 0), (12, 0.4), (15.75, 0.9), (16, 1.0), (32, 1.0), (32.01, 0)])
    out = svf(out, cutoff, q=0.9, poles=4) * level[:, None]
    out[15 * BAR + 3 * BEAT : 16 * BAR] *= np.linspace(1, 0, BEAT)[:, None] ** 4
    out = hp(out, 180.0) * sidechain(0.6, 0.5)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.5, lowcut=350.0, seed=21)
    return shelf(out + wet * db(-14), 4000.0, 4.0)  # 帯域合わせの EQ


def lead_note(freq: float, gate_n: int, rng: np.random.Generator) -> np.ndarray:
    n = gate_n + int(0.04 * SR)
    t = np.arange(n) / SR
    x = supersaw(freq, n, rng, 16.0, 0.7)
    x += stereo(square(freq, n, rng.random())) * 0.25
    x = svf(x, 4500.0 + 6000.0 * np.exp(-t / 0.05), q=0.8)
    return x * adsr(n, gate_n, 0.002, 0.08, 0.6, 0.02)[:, None]


def melody(voice, transpose: int = 0, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    segments = [np.zeros((BAR + SR // 2, 2)) for _ in range(4)]
    for b, pos, length, m in MELODY:
        add(segments[b], voice(midi_hz(m + transpose), int(length * S16 * 0.85), rng), pos * S16)
    return segments


def lead() -> np.ndarray:
    out = place(melody(lead_note), bars((16, 32)))
    out += place(melody(lead_note, 12, seed=8), bars((24, 32))) * 0.35
    out = hp(out, 250.0) * sidechain(0.35, 0.4)
    out = soft_clip(out, 0.6 * np.abs(out).max())
    out = out + delay(out, 3 * S16 / SR, 0.3, 5000.0) * db(-14)
    wet = reverb(out, rt60=1.4, predelay=0.02, bright=0.5, lowcut=400.0, seed=22)
    return shelf(out + wet * db(-14), 4000.0, 4.0)  # 帯域合わせの EQ


def pluck_note(freq: float, vel: float) -> np.ndarray:
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    x = saw(freq, n) + saw(freq * 1.006, n, 0.37)
    x = svf(x, 400.0 + 5000.0 * vel * np.exp(-t / 0.04), q=1.5, poles=4)
    return x * np.minimum(1.0, t / 0.002) * np.exp(-t / 0.06) * vel


def pluck() -> np.ndarray:
    order = [0, 1, 2, 3, 2, 1, 0, 2, 3, 2, 1, 3, 0, 1, 2, 1]
    rng = np.random.default_rng(14)
    segments = []
    for chord in CHORDS:
        seg = np.zeros(BAR + int(0.2 * SR))
        for pos in (0, 2, 3, 4, 6, 8, 10, 11, 12, 14):  # 8 分を中心に、ところどころ 16 分を挟む
            v = 1.0 if pos % 4 == 0 else 0.6
            add(seg, pluck_note(midi_hz(chord.arp[order[pos]]), v), pos * S16)
        segments.append(seg)
    left = place(segments, bars((8, 16), (24, 32)))
    # 左右で少しずらした層を重ねて広げる
    right = np.roll(left, int(0.009 * SR), axis=0) * rng.uniform(0.9, 1.0)
    out = np.stack([left[:, 0], right[:, 1]], axis=1)
    out = hp(out, 250.0) * sidechain(0.4, 0.45)
    out = out + delay(out, 3 * S16 / SR, 0.35, 4000.0) * db(-10)
    wet = reverb(out, rt60=1.6, predelay=0.02, bright=0.45, lowcut=400.0, seed=23)
    return out + wet * db(-12)


def pad_chord(notes: list[int], n: int, env: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((n, 2))
    for m in notes:
        f = midi_hz(m)
        x = pan(saw(f * 1.004, n, rng.random()), -0.8) + pan(saw(f * 0.996, n, rng.random()), 0.8)
        out += x * env[:, None]
    return out


def pad() -> np.ndarray:
    rng = np.random.default_rng(13)
    n = BAR + int(0.6 * SR)
    env = adsr(n, BAR, 0.3, 1.0, 0.9, 0.4)
    out = place([pad_chord(c.pad, n, env, rng) for c in CHORDS], bars((4, 16), (32, 40)))
    level = automate([(0, 0), (4, 0), (4.01, 0.5), (8, 0.5), (8.01, 1.0), (16, 1.0), (16.01, 0),
                      (32, 0), (32.01, 0.5), (40, 0.3), (44, 0)])
    out = svf(out, 2200.0, q=0.7, poles=4) * level[:, None]
    out = hp(out, 200.0)
    wet = reverb(out, rt60=3.0, predelay=0.03, bright=0.4, lowcut=300.0, seed=26)
    return out * db(-2) + wet * db(-6)


def vocal_loop(path: str) -> np.ndarray:
    """170 BPM の 1 小節のループを、ピッチを変えずにこの曲の 1 小節に合わせる。"""
    x = load(path, trim_db=None)
    y = stretch(x, BAR / len(x))
    out = np.zeros((BAR, 2))
    out[: min(BAR, len(y))] = y[:BAR]
    return fade(out, 0.002, 0.005)


def vox_pad() -> np.ndarray:
    """コード名つきの声のパッド。E♭ と B♭ は D と A を半音上げて作る。"""
    loops = [
        vocal_loop(f"{GV}/Vocal Pad Loops/170bpm/GV_VocPad_170-Gmin.wav"),
        shift(vocal_loop(f"{GV}/Vocal Pad Loops/170bpm/GV_VocPad_170-Dmaj.wav"), 1.0, formant=True),
        shift(vocal_loop(f"{GV}/Vocal Pad Loops/170bpm/GV_VocPad_170-Amaj.wav"), 1.0, formant=True),
        vocal_loop(f"{GV}/Vocal Pad Loops/170bpm/GV_VocPad_170-Fmaj.wav"),
    ]
    out = place(loops, bars((8, 32)))
    level = automate([(0, 0), (8, 0), (8.01, 1.0), (16, 1.0), (16.01, 0.6), (32, 0.6), (32.01, 0)])
    out = hp(out * level[:, None], 250.0) * sidechain(0.5, 0.5)
    wet = reverb(out, rt60=2.5, predelay=0.03, bright=0.45, lowcut=400.0, seed=27)
    return out + wet * db(-8)


def vox_chop() -> np.ndarray:
    """切り貼りした声のループ。ブレイクとドロップの 2 小節ごとの後半に置く。"""
    loops = [vocal_loop(f"{GV}/Vocal Mash Loops/170bpm/GV_VocMashA_170-0{k}.wav") for k in (1, 3, 4, 7)]
    out = place(loops, bars((9, 10), (11, 12), (17, 18), (19, 20), (21, 22), (23, 24),
                            (25, 26), (27, 28), (29, 30), (31, 32)))
    out = hp(out, 300.0) * sidechain(0.4, 0.4)
    wet = reverb(out, rt60=1.5, predelay=0.02, bright=0.5, lowcut=400.0, seed=28)
    return out + wet * db(-12)


# ================================================================ FX


def riser() -> np.ndarray:
    out = np.zeros((N, 2))

    def up(end_bar: float, length_bars: float, level: float, seed: int) -> None:
        n = int(length_bars * BAR)
        p = np.arange(n) / n
        x = svf(noise(n, seed), 300.0 * (40.0**p), q=2.5, mode="bp") * 2.0
        x *= (p**2.2)[:, None] * level
        add(out, fade(x, 0, 0.01), int(end_bar * BAR) - n)

    up(8, 2, 0.5, 30)
    up(15.75, 3.75, 1.0, 32)
    up(32, 2, 0.5, 34)
    out = hp(out, 220.0)
    wet = reverb(out, rt60=2.0, predelay=0.02, bright=0.6, lowcut=400.0, seed=29)
    return out + wet * db(-9)


def impact() -> np.ndarray:
    crash = load("One Shots/Drums/Cymbal/Crash 909.aif")
    slam = load("packs/musicradar-impact/musicradar-impact-samples/Synth Impacts/Synth Impact 01.wav")
    out = np.zeros((N, 2))
    for b, lv in ((8, 0.6), (16, 1.0), (24, 0.6), (32, 0.7)):
        add(out, hp(crash, 400.0), b * BAR, lv * 0.6)
    for b in (8, 16):
        add(out, fade(hp(slam[: int(2.5 * SR)], 140.0), 0, 0.5), b * BAR, 0.6)
    wet = reverb(out, rt60=2.5, predelay=0.0, bright=0.55, lowcut=300.0, seed=31)
    return out + wet * db(-8)


def siren() -> np.ndarray:
    """ドロップの頭で鳴らすアラーム。"""
    alarm = load(f"{DJ}/FX/Jungle FX Alarm.wav")[: int(2 * BAR)]
    out = np.zeros((N, 2))
    for b, lv in ((16, 1.0), (24, 0.7)):
        add(out, fade(alarm, 0, 0.3), b * BAR, lv)
    return hp(out, 300.0)


# ================================================================ ミックス


DROP = (16, 32)
BREAK = (8, 16)

TRACKS = [
    Part("Kick", kick, -18.95, DROP, 14, 4),
    Part("Snare", snare, -23.55, DROP, 15, 4),
    Part("Hats", hats, -19.55, DROP, 17, 4),
    Part("Break", breakbeat, -19.55, DROP, 16, 2),
    Part("Fills", fills, -23.0, (12, 16), 28, 8),
    Part("Sub", sub, -23.95, DROP, 9, 4),
    Part("Reese", reese, -26.45, DROP, 22, 4),
    Part("Chords", chords, -18.0, DROP, 24, 4),
    Part("Lead", lead, -17.5, DROP, 12, 8),
    Part("Pluck", pluck, -21.5, (24, 32), 21, 4),
    Part("Pad", pad, -25.0, BREAK, 19, 4),
    Part("VoxPad", vox_pad, -23.0, BREAK, 26, 4),
    Part("VoxChop", vox_chop, -22.0, DROP, 20, 4),
    Part("Riser", riser, -25.0, (12, 16), 41, 4),
    Part("Impact", impact, -33.0, DROP, 27, 8),
    Part("Siren", siren, -33.0, DROP, 40, 8),
]
