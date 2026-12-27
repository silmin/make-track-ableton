"""曲を合成して、Live のプロジェクトとプレビュー音源を書き出す。

    uv run python build.py songs/<曲のフォルダ>

1. song.py の各パートを曲全体の長さのステムとして合成する
2. ステムを無音で区切り、同じ内容のものをまとめてクリップ用の WAV にする
3. クリップをアレンジメントに並べた Live Set (.als) を作る
4. Live が再生するのと同じ計算（クリップの音 × フェーダー → マスターのデバイス）でプレビューを作る
   マスターが Limiter のときだけは、Live のものではなく dsp.limiter による近似

song.py が定義するもの:

    TITLE     曲名。プロジェクトと音源のファイル名になる
    GRID      arrange.Grid。テンポと、曲本体の小節数。余韻の小節 (tail) がその後ろに付く
    SECTIONS  [(名前, 開始小節, 小節数)]。ロケーターとクリップ名になる。余韻の区間も入れる
    TRACKS    [arrange.Part]。Live のトラックになる順
    LIMITER   マスターの Limiter の (ゲイン dB, シーリング dB)
    CLIP      マスターをハードクリップするときの (持ち上げ量 dB, シーリング dB)。LIMITER の代わりに定義する
    LOOP      Live のループ範囲 (開始小節, 小節数)

音量の決まり方:

- 各パートは、基準区間 (Part.ref) の音量が Part.loudness になるように増減される
- そのあとミックス全体を、トゥルーピークが MASTER_PEAK_DB になるように増減する。
  つまり Part.loudness はパート同士の差だけが効き、曲全体の音量は LIMITER のゲインか CLIP の持ち上げ量で決まる
- CLIP は、マスターを強くクリップして仕上げるジャンルのためのもの。持ち上げた音のうち、
  シーリングを超えた分を切り落とす。Live では Saturator（Digital Clip）になる
- 余韻の最後の 2 小節は自動でフェードアウトする
- ミックスのピークを作っているトラックが大きすぎると、そのピークに合わせて全体が小さくなる。
  どのトラックがピークを作っているかは、ビルドが出す「ピークの内訳」でわかる

最後に、ピークの内訳と、LIMITER のゲインの上限（目安）を出す。CLIP の曲では、上限の代わりに
持ち上げ量ごとの音量を出す。「プレビュー」と持ち上げ量ごとの音量は measure.py の LUFS と同じ測り方
（ゲートあり）。「リミッター前」「クリップ前」の音量はゲートなしで、Part.loudness と同じ測り方。
仕上がりが目安から外れると「注意:」の行も出す。小節の番号は song.py と同じで、0 から数える。

この曲を Live で開いているときは、ビルドの前に Live を終了させる（未保存の変更があれば中止する）。
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import soundfile as sf
from scipy import signal

from dsp import SR, db, hard_clip, integrated, limiter, loudness, true_peak
from liveset import Clip, Track, build_set, live_has_open, quit_live
from measure import BANDS

MASTER_PEAK_DB = -1.0  # リミッター前のミックスのトゥルーピーク
FILE_PEAK_DB = -1.0  # 各トラックのサンプルはここまで正規化し、差はフェーダーで付ける
SILENCE = db(-72.0)

# 仕上がりの目安。外れると「注意」を出す。値は出発点で、聴いた結果に合わせて直す。
# 聴いて問題が出なかった手本 songs/while-you-sleep は、ゲイン 4 dB、効くサンプル 0.05 %
MAX_LIMITER_GAIN_DB = 6.0
MAX_LIMITED_PERCENT = 0.5  # リミッターが効くサンプルの割合。ゲインの上限はこれと上の小さいほうで決まる
# リミッター前の、いちばん大きい 8 小節の音量（LUFS）。曲全体ではなく大きい場面で見るのは、
# 静かな場面の長さで値が変わらないようにするため。手本は -11.4、songs/ の曲は -11.4〜-13.2
MIN_DRY_LOUDNESS = -13.5
PEAK_SPOTS = 4  # ピークの内訳を調べる箇所の数
CLIP_STEPS = range(6, 25, 2)  # 音量の見込みを出す、CLIP の持ち上げ量（dB）


def open_song(folder: str | Path) -> tuple[ModuleType, Path, Path]:
    """曲のフォルダの song.py を読み込み、(曲, Live のプロジェクトのフォルダ, 音源のフォルダ) を返す。"""
    folder = Path(folder).resolve()
    spec = importlib.util.spec_from_file_location("song", folder / "song.py")
    if spec is None or spec.loader is None or not (folder / "song.py").exists():
        raise SystemExit(f"song.py がありません: {folder}")
    song = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(song)
    if hasattr(song, "LIMITER") == hasattr(song, "CLIP"):
        raise SystemExit("song.py には LIMITER か CLIP のどちらか一方を定義してください")
    return song, folder / f"{song.TITLE} Project", folder / "render"


def master(song: ModuleType, dry: np.ndarray) -> np.ndarray:
    """マスターのデバイスを通した音。CLIP は Live と同じ計算、LIMITER は dsp.limiter による近似。"""
    if hasattr(song, "CLIP"):
        return hard_clip(dry * db(song.CLIP[0]), db(song.CLIP[1]))
    return limiter(dry, *song.LIMITER)


def regions(stem: np.ndarray, tile_bars: int, beat: int) -> list[tuple[int, int]]:
    """音が鳴っている範囲を拍単位で求め、tile_bars 小節ごとに区切る。"""
    beats = len(stem) // beat
    active = np.abs(stem[: beats * beat]).reshape(beats, -1).max(axis=1) > SILENCE
    out = []
    tile = tile_bars * 4
    b = 0
    while b < beats:
        if not active[b]:
            b += 1
            continue
        end = b
        while end < beats and active[end]:
            end += 1
        while b < end:
            nxt = min(end, (b // tile + 1) * tile)
            out.append((b, nxt))
            b = nxt
    return out


def section_at(sections: list[tuple[str, int, int]], beat: int) -> str:
    for name, start, length in sections:
        if start * 4 <= beat < (start + length) * 4:
            return name
    return sections[-1][0]


def print_band_shares(stems: dict[str, np.ndarray]) -> None:
    """各帯域のエネルギーと、左右の差（サイド成分）のエネルギーを、どのトラックがどれだけ担っているかを表にする。

    マスターのデバイスを通す前のステムで計算する。
    """
    power = {}
    for name, stem in stems.items():
        f, p = signal.welch(stem.mean(axis=1), SR, nperseg=8192)
        side = float(((stem[:, 0] - stem[:, 1]) ** 2).sum())
        power[name] = [p[(f >= lo) & (f < hi)].sum() for _, lo, hi in BANDS] + [side]
    total = np.sum(list(power.values()), axis=0)
    print("帯域ごとの内訳（その帯域のエネルギーのうち、トラックが占める割合 %。side は左右の差の成分）")
    print(" " * 10 + " ".join(f"{name:>6s}" for name in [b[0] for b in BANDS] + ["side"]))
    for name, shares in power.items():
        print(f"  {name:8s}" + " ".join(f"{100 * v / t:6.0f}" for v, t in zip(shares, total)))


def loudest(x: np.ndarray, length: int) -> float:
    """length サンプルの区間を半分ずつずらして測ったうちの、いちばん大きい音量。"""
    return max(loudness(x[i : i + length]) for i in range(0, max(len(x) - length, 1), length // 2))


def peak_makeup(stems: dict[str, np.ndarray], mix: np.ndarray, beat: int) -> tuple[np.ndarray, dict[str, float]]:
    """ミックスのピークを、どのトラックが作っているかを調べる。

    拍ごとのピークが高い順に PEAK_SPOTS か所を取り、いちばん高いものから 1 dB 以内の箇所を使う。
    その瞬間の各トラックの値を、ミックスのピークに占める割合（%）にして返す。
    打ち消す向きのトラックは負になる。返すのは (箇所のサンプル位置。高い順, {トラック: 割合})。
    """
    beats = len(mix) // beat
    level = np.abs(mix[: beats * beat]).max(axis=1).reshape(beats, beat)
    top = np.argsort(level.max(axis=1))[::-1][:PEAK_SPOTS]
    top = top[level[top].max(axis=1) >= level.max() * db(-1.0)]
    at = top * beat + level[top].argmax(axis=1)
    side = np.abs(mix[at]).argmax(axis=1)
    sign = np.sign(mix[at, side])
    total = np.abs(mix[at, side]).sum()
    return at, {name: float(100 * (stem[at, side] * sign).sum() / total) for name, stem in stems.items()}


def main(folder: str) -> None:
    song, project, render = open_song(folder)
    title, grid = song.TITLE, song.GRID
    beat, bar, n = grid.beat, grid.bar, grid.n
    samples = project / "Samples" / "Processed"
    # 開いているセットのサンプルを書き換えると、Live はそれを読み直し、
    # 終了のときに保存の確認を出して止まるようになる。先に閉じておく
    if live_has_open(project) and not quit_live():
        raise SystemExit("Live がこの曲を開いていて、終了できませんでした（未保存の変更があると終了しません）。"
                         "Live を閉じてから実行してください。")

    ending = np.ones(n)
    ending[-2 * bar :] = np.linspace(1.0, 0.0, 2 * bar) ** 2  # 最後の 2 小節で余韻を消す
    stems = {}
    for part in song.TRACKS:
        x = part.render()[:n]
        if x.shape != (n, 2):
            raise SystemExit(f"{part.name}: ステムの形が {x.shape} です（必要なのは {(n, 2)}）")
        ref = x[part.ref[0] * bar : part.ref[1] * bar]
        if np.abs(ref).max() < SILENCE:
            raise SystemExit(f"{part.name}: 基準区間 {part.ref} で音が鳴っていません")
        stems[part.name] = x * db(part.loudness - loudness(ref)) * ending[:, None]
        print(f"  {part.name:8s} 合成")

    mix = sum(stems.values())
    scale = db(MASTER_PEAK_DB) / true_peak(mix)

    if samples.exists():
        shutil.rmtree(samples)
    samples.mkdir(parents=True)

    tracks = []
    preview = np.zeros((n, 2))
    for index, part in enumerate(song.TRACKS, start=1):
        name, color = part.name, part.color
        stem = stems[name] * scale
        fader = float(np.abs(stem).max() / db(FILE_PEAK_DB))
        is_mono = bool(np.abs(stem[:, 0] - stem[:, 1]).max() < 1e-7)
        unique: list[tuple[np.ndarray, Path]] = []
        per_section: dict[str, int] = {}
        clips = []
        for start, end in regions(stem, part.tile, beat):
            audio = stem[start * beat : end * beat] / fader
            path = next(
                (p for a, p in unique if a.shape == audio.shape and np.abs(a - audio).max() < 1e-6),
                None,
            )
            if path is None:
                section = section_at(song.SECTIONS, start)
                k = per_section.get(section, 0)
                per_section[section] = k + 1
                path = samples / f"{index:02d} {name} - {section} {chr(65 + k)}.wav"
                sf.write(path, audio[:, 0] if is_mono else audio, SR, subtype="PCM_24")
                unique.append((audio, path))
            written = next(a for a, p in unique if p == path)
            preview[start * beat : end * beat] += written * fader
            clips.append(
                Clip(
                    name=path.stem.split(" ", 1)[1],
                    file=path,
                    start=float(start),
                    length=float(end - start),
                    frames=len(audio),
                    sample_rate=SR,
                    color=color,
                )
            )
        tracks.append(Track(name, color, fader, clips))
        print(
            f"  {name:8s} クリップ {len(clips):3d} / ファイル {len(unique):3d} / "
            f"フェーダー {20 * np.log10(fader):6.1f} dB / ピーク {20 * np.log10(np.abs(stem).max()):6.1f} dBFS / "
            f"{'mono' if is_mono else 'stereo'}"
        )

    locators = [(start * 4.0, name) for name, start, _ in song.SECTIONS]
    loop = (song.LOOP[0] * 4.0, song.LOOP[1] * 4.0)
    clip = getattr(song, "CLIP", None)
    build_set(project / f"{title}.als", tracks, grid.bpm, locators, loop=loop,
              limiter=None if clip else song.LIMITER, clip=clip)

    render.mkdir(exist_ok=True)
    dry = preview
    preview = master(song, dry)
    gain_db, ceiling_db = clip or song.LIMITER
    reduced = np.abs(dry).max(axis=1) * db(gain_db) > db(ceiling_db)
    wav = render / f"{title} (preview).wav"
    sf.write(wav, preview, SR, subtype="PCM_24")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "320k",
         str(wav.with_suffix(".mp3"))],
        check=True,
    )
    print_band_shares(stems)
    size = sum(p.stat().st_size for p in samples.glob("*.wav")) / 1e6
    print(f"サンプル {len(list(samples.glob('*.wav')))} 個 / {size:.0f} MB")
    # 表示と判定がずれないように、表示する桁に丸めてから目安と比べる
    dry_loudness, limited = round(loudest(dry, 8 * bar), 1), 100 * reduced.mean()
    print(f"{'クリップ前' if clip else 'リミッター前'}: トゥルーピーク {20 * np.log10(true_peak(dry)):.2f} dBTP / "
          f"音量 {loudness(dry):.1f} LUFS / いちばん大きい 8 小節 {dry_loudness:.1f} LUFS")
    at, makeup = peak_makeup(stems, mix, beat)
    where = f"小節 {at[0] // bar} の {at[0] % bar // beat + 1} 拍目（{section_at(song.SECTIONS, at[0] // beat)}）"
    shares = sorted(makeup.items(), key=lambda kv: -kv[1])
    print(f"ピークの内訳: {where}" + (f"など {len(at)} か所" if len(at) > 1 else "") + "。"
          + " / ".join(f"{name} {share:.0f} %" for name, share in shares[:5] if share >= 5))
    print(f"プレビュー: {len(preview) / SR:.1f} 秒 / ピーク {20 * np.log10(np.abs(preview).max()):.2f} dBFS / "
          f"音量 {integrated(preview):.1f} LUFS / "
          f"{'切り落とされるサンプル' if clip else 'リミッターが効くサンプル'} {limited:.2f} %")
    print(f"テンポ {grid.bpm:.2f} BPM / {wav}")
    if clip:
        # 切り落とす量が増えるほど音量は上がりにくくなるので、持ち上げ量は差し引きでは決められない
        print("CLIP の持ち上げ量ごとの音量（LUFS）: " + " / ".join(
            f"{d} → {integrated(hard_clip(dry * db(d), db(ceiling_db))):.1f}" for d in CLIP_STEPS))
        return
    # リミッターが効くサンプルが目安ちょうどになるゲイン。リミッター前の波形だけで決まる
    edge = np.quantile(np.abs(dry).max(axis=1), 1.0 - MAX_LIMITED_PERCENT / 100.0)
    gain_limit = np.floor(min(MAX_LIMITER_GAIN_DB, song.LIMITER[1] - 20 * np.log10(edge)) * 10) / 10
    print(f"LIMITER のゲインの上限（目安）: {gain_limit:.1f} dB")
    if dry_loudness < MIN_DRY_LOUDNESS:
        print(f"注意: リミッター前の音量が低い（いちばん大きい 8 小節が {dry_loudness:.1f} LUFS、目安は "
              f"{MIN_DRY_LOUDNESS:.1f} 以上）。ピークの内訳で割合の大きい {shares[0][0]} が全体を小さくしている")
    if song.LIMITER[0] > gain_limit:
        print(f"注意: LIMITER のゲインが {song.LIMITER[0]:.1f} dB で、上限の {gain_limit:.1f} dB を超えている"
              f"（リミッターが効くサンプル {limited:.2f} %）")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: uv run python build.py songs/<曲のフォルダ>")
    main(sys.argv[1])
