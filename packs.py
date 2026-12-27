"""使える素材（サンプル）を探す。

    uv run python packs.py                  置き場ごとの件数
    uv run python packs.py kick 909         パスに語をすべて含むファイル（大文字小文字は区別しない）
    uv run python packs.py --pitch glock    実際に鳴る音の高さの推定も出す（音程のある素材の確認用）

探す場所は、このプロジェクトの packs/ と、Live の Core Library の Samples。
表示されるパスは、そのまま dsp.load() に渡せる。

--pitch の推定は、音名とセント（G5+12 は G5 より 12 セント高い）。セントは目安で、倍音の強い音では
1 本ずつの推定が外れることもある。ファイル名に音名があれば、最後に音名との差をまとめて出すので、そちらで判断する。
差がそろわないときは「ほかは」に続けて残りの差も出す。±12 や +7 が混じるのは、オクターブ違いや 5 度の層を
重ねた音色で、推定がどの層を拾うかがファイルごとに変わるため。そういう音色は、旋律として聞こえる高さが
いちばん多い差より 1 オクターブ上のことがある（例は packs/SOURCES.md の Rave_Lead）。
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from dsp import CORE, ROOT, named_note

AUDIO = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg"}
LIMIT = 200


def samples() -> list[tuple[str, Path]]:
    """(dsp.load() に渡すパス, ファイルの場所) の一覧。"""
    found = []
    for base, prefix in ((ROOT / "packs", "packs/"), (CORE, "")):
        if base.is_dir():
            found += [(prefix + str(p.relative_to(base)), p) for p in sorted(base.rglob("*"))
                      if p.is_file() and p.suffix.lower() in AUDIO]
    return found


def summary(found: list[tuple[str, Path]]) -> None:
    """フォルダの上から 2 階層ごとの件数を出す。"""
    counts = Counter("/".join(name.split("/")[:-1][:2]) for name, _ in found)
    for folder, count in sorted(counts.items()):
        print(f"{count:6d}  {folder}")
    if not any(name.startswith("packs/") for name, _ in found):
        print("packs/ に素材はありません（Core Library のみ）")


def pitch(path: Path) -> float | None:
    """鳴り始めから 0.5 秒の、音の高さの推定（小数つきの MIDI ノート番号）。音程が取れなければ None。"""
    try:
        y, rate = librosa.load(path, sr=22050, mono=True, duration=3.0)
        begin = int(np.argmax(np.abs(y) > 0.1 * np.abs(y).max()))
        f0 = librosa.yin(y[begin : begin + rate // 2], fmin=40.0, fmax=4200.0, sr=rate)
        return float(librosa.hz_to_midi(np.median(f0)))
    except Exception:
        return None


def note(midi: float | None) -> str:
    """音名とセント。69.12 → A4+12。"""
    if midi is None:
        return ""
    nearest = round(midi)
    return f"{librosa.midi_to_note(nearest, unicode=False)}{round((midi - nearest) * 100):+d}"


def search(found: list[tuple[str, Path]], words: list[str], with_pitch: bool) -> None:
    hits = [(name, path) for name, path in found if all(w.lower() in name.lower() for w in words)]
    offsets = []  # 推定した高さと、ファイル名の音名（C4 = 60）との差。半音
    for name, path in hits[:LIMIT]:
        try:
            info = sf.info(path)
            detail = f"{info.duration:7.2f} 秒  {info.channels}ch"
        except Exception:  # 読めない形式でも一覧には出す
            detail = "      ? 秒     "
        if with_pitch:
            midi, named = pitch(path), named_note(path.stem)
            detail += f"  {note(midi):7s}"
            if midi is not None and named is not None:
                offsets.append(round(midi - named))
        print(f"{detail}  {name}")
    if len(hits) > LIMIT:
        print(f"... ほか {len(hits) - LIMIT} 件（語を足して絞ってください）")
    print(f"{len(hits)} 件")
    if offsets:
        (semis, count), *others = Counter(offsets).most_common()
        print(f"ファイル名の音名との差: {semis:+d} 半音が {count}/{len(offsets)} 件（sampled() に渡す c4 は {60 + semis}）"
              + ("。ほかは " + "、".join(f"{s:+d} が {c} 件" for s, c in others) if others else ""))


if __name__ == "__main__":
    all_samples = samples()
    words = [a for a in sys.argv[1:] if a != "--pitch"]
    if words:
        search(all_samples, words, "--pitch" in sys.argv)
    else:
        summary(all_samples)
