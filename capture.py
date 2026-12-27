"""Live に曲を実際に再生させ、マスターの出力を録音して曲の render/ に保存する。

    uv run python capture.py songs/<曲のフォルダ>

Live の「書き出し」は外から操作できないので、代わりに次のことをする。

1. Live が起動していれば、通常の終了を頼む。未保存の変更があって終了しなければ中止する
2. マスターのデバイス（Limiter か Saturator）の前後に Max for Live の録音デバイスを差し込んだ、
   コピーのセットを作る
3. そのセットで Live を起動する。デバイスは読み込まれると自分で録音を始め、
   後段のデバイスが再生の開始と停止を行う（曲の長さぶん実時間がかかる）
4. 手前の録音を、プロジェクトのファイルから計算したミックスと突き合わせて、
   Live が設計どおりに再生したかを確かめる。マスターが Saturator（song.py の CLIP）のときは、
   後ろの録音も、手前の録音に同じクリップをかけたものと突き合わせる
5. 後ろの録音（Live のマスター出力そのもの）を render/ に保存する
6. Live を終了し、完成したセットで開き直す

録音中にスピーカーから音は出ない。後段のデバイスは音を通さず、
コピーのセットではマスターフェーダーも最小にしてある。
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from build import master, open_song
from dsp import SR, db, hard_clip, integrated
from liveset import LIVE, POINTEE_TAGS, quit_live

# Max デバイスをセットに入れるための XML は、デモ曲に入っているものを借りる
DEMO = Path(
    f"/Applications/{LIVE}.app/Contents/App-Resources/Core Library/Lessons/Demo Songs"
    "/Chuck Sutton - Patience (Live 12 Suite Demo).als"
)
MASTER_FADER_MIN = "0.0003162277571"

# Max のパッチャーの共通部分。Live 付属の「Max Audio Effect.amxd」に合わせてある。
# デバイスまわりは、動作を確認できたこの形から変えると Live が読み込み時に落ちることがあった
# （項目を減らした版と、セット側の定義を空にした版。どの違いが原因かは切り分けていない）
PATCHER_HEAD = {
    "fileversion": 1,
    "appversion": {"major": 8, "minor": 1, "revision": 2, "architecture": "x64", "modernui": 1},
    "classnamespace": "box",
    "rect": [100.0, 100.0, 700.0, 400.0],
    "openrect": [0.0, 0.0, 0.0, 169.0],
    "bglocked": 0,
    "openinpresentation": 0,
    "default_fontsize": 10.0,
    "default_fontface": 0,
    "default_fontname": "Arial Bold",
    "gridonopen": 1,
    "gridsize": [8.0, 8.0],
    "devicewidth": 0.0,
    "description": "",
    "digest": "",
    "tags": "",
    "style": "",
    "subpatcher_template": "",
}
PATCHER_TAIL = {
    "dependency_cache": [],
    "latency": 0,
    "project": {
        "version": 1,
        "creationdate": 3590052493,
        "modificationdate": 3590052493,
        "viewrect": [0.0, 0.0, 300.0, 500.0],
        "autoorganize": 1,
        "hideprojectwindow": 1,
        "showdependencies": 1,
        "autolocalize": 0,
        "contents": {"patchers": {}},
        "layout": {},
        "searchpath": {},
        "detailsvisible": 0,
        "amxdtype": 1633771873,  # 'aaaa' = オーディオエフェクト
        "readonly": 0,
        "devpathtype": 0,
        "devpath": ".",
        "sortmode": 0,
        "viewmode": 0,
    },
    "autosave": 0,
}


def make_recorder(path: Path, wav: Path, seconds: float, wait_ms: int, controller: bool) -> None:
    """録音用の Max for Live デバイス (.amxd) を書き出す。

    読み込みから wait_ms 後に録音を始める。controller=True のデバイスは
    録音開始の 0.5 秒後に Live の再生を始め、録音が終わると止める。また音を後段に通さない。
    """
    ms = int(seconds * 1000)
    quoted = f'"{wav}"' if " " in str(wav) else str(wav)
    boxes: dict[int, tuple[str, str, int, int]] = {
        1: ("newobj", "plugin~", 2, 2),
        3: ("newobj", "sfrecord~ 2", 2, 1),
        4: ("newobj", "live.thisdevice", 1, 3),
        5: ("newobj", f"delay {wait_ms}", 2, 1),
        6: ("newobj", "t b b b b", 1, 4),
        7: ("message", f"open {quoted} wave", 2, 1),
        8: ("message", f"record {ms}", 2, 1),
        17: ("message", "samptype int24", 2, 1),
    }
    lines = [(4, 0, 5, 0), (5, 0, 6, 0), (6, 3, 17, 0), (17, 0, 3, 0), (6, 2, 7, 0), (7, 0, 3, 0),
             (6, 1, 8, 0), (8, 0, 3, 0), (1, 0, 3, 0), (1, 1, 3, 1)]
    if controller:
        boxes |= {
            9: ("newobj", "delay 500", 2, 1),
            10: ("newobj", "t b b", 1, 2),
            11: ("message", "path live_set", 2, 1),
            12: ("newobj", "live.path", 2, 3),
            13: ("newobj", "live.object", 2, 1),
            14: ("message", "call start_playing", 2, 1),
            15: ("newobj", f"delay {ms + 1500}", 2, 1),
            16: ("message", "call stop_playing", 2, 1),
        }
        lines += [(6, 0, 9, 0), (9, 0, 10, 0), (10, 1, 11, 0), (11, 0, 12, 0), (12, 0, 13, 1),
                  (10, 0, 14, 0), (14, 0, 13, 0), (6, 0, 15, 0), (15, 0, 16, 0), (16, 0, 13, 0)]
    else:  # 音をそのまま後段に渡す
        boxes[2] = ("newobj", "plugout~", 2, 2)
        lines += [(1, 0, 2, 0), (1, 1, 2, 1)]

    def box(i: int, kind: str, text: str, nin: int, nout: int) -> dict:
        b = {"id": f"obj-{i}", "maxclass": kind, "numinlets": nin, "numoutlets": nout, "text": text,
             "patching_rect": [20.0 + 150.0 * (i % 4), 20.0 + 40.0 * (i // 4), 140.0, 20.0]}
        if nout:
            b["outlettype"] = ["signal" if "~" in text else ""] * nout
        return {"box": b}

    patcher = PATCHER_HEAD | {
        "boxes": [box(i, *spec) for i, spec in boxes.items()],
        "lines": [{"patchline": {"source": [f"obj-{a}", ao], "destination": [f"obj-{b}", bi]}}
                  for a, ao, b, bi in lines],
    } | PATCHER_TAIL
    body = json.dumps({"patcher": patcher}, indent="\t").encode() + b"\n\x00"
    header = b"ampf" + struct.pack("<I", 4) + b"aaaa" + b"meta" + struct.pack("<I", 4) + b"\x00" * 4
    path.write_bytes(header + b"ptch" + struct.pack("<I", len(body)) + body)


def make_capture_set(src: Path, dst: Path, pre: Path, post: Path) -> None:
    """マスターのデバイス（Limiter か Saturator）の前に pre、最後に post のデバイスを差し込んだセットを書き出す。"""
    with gzip.open(DEMO, "rb") as f:
        proto = next(ET.parse(f).getroot().iter("MxDeviceAudioEffect"))
    with gzip.open(src, "rb") as f:
        tree = ET.parse(f)
    live_set = tree.getroot().find("LiveSet")
    next_pointee = int(live_set.find("NextPointeeId").get("Value"))
    main = live_set.find("MainTrack")
    devices = main.find("DeviceChain/DeviceChain/Devices")
    master_index = next(i for i, d in enumerate(devices) if d.tag in ("Limiter", "Saturator"))
    next_id = max(int(d.get("Id")) for d in devices) + 1
    for index, amxd in ((len(devices), post), (master_index, pre)):
        # デバイスの定義は借り物のまま、参照先のファイルだけを差し替える
        device = copy.deepcopy(proto)
        device.set("Id", str(next_id))
        next_id += 1
        for node in device.iter():
            if node.tag in POINTEE_TAGS:
                node.set("Id", str(next_pointee))
                next_pointee += 1
        ref = device.find("PatchSlot/Value/MxPatchRef/FileRef")
        ref.find("RelativePathType").set("Value", "1")
        ref.find("RelativePath").set("Value", os.path.relpath(amxd, dst.parent))
        ref.find("Path").set("Value", str(amxd))
        ref.find("OriginalFileSize").set("Value", str(amxd.stat().st_size))
        ref.find("OriginalCrc").set("Value", "0")
        device.find("PatchSlot/Value/MxPatchRef/LastModDate").set("Value", str(int(amxd.stat().st_mtime)))
        devices.insert(index, device)
    live_set.find("NextPointeeId").set("Value", str(next_pointee))
    main.find("DeviceChain/Mixer/Volume/Manual").set("Value", MASTER_FADER_MIN)
    with gzip.open(dst, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding="utf-8", xml_declaration=False)


def project_mix(live_set: Path, n: int, beat: int) -> np.ndarray:
    """プロジェクトの .als とサンプルを読んで、クリップの音 × フェーダーを足し合わせる。"""
    with gzip.open(live_set, "rb") as f:
        root = ET.parse(f).getroot()
    mix = np.zeros((n, 2))
    for track in root.find("LiveSet/Tracks").findall("AudioTrack"):
        fader = float(track.find("DeviceChain/Mixer/Volume/Manual").get("Value"))
        for clip in track.iter("AudioClip"):
            audio, _ = sf.read(live_set.parent / clip.find("SampleRef/FileRef/RelativePath").get("Value"),
                               always_2d=True)
            start = int(float(clip.get("Time")) * beat)
            mix[start : start + len(audio)] += audio * fader
    return mix


def locate(ref: np.ndarray, recorded: np.ndarray, rate: int) -> int:
    """録音の中で ref が始まる位置（サンプル）を相互相関で求める。"""
    n = min(rate * 30, len(recorded) // 2)
    corr = signal.fftconvolve(recorded[: n + rate * 15].mean(axis=1), ref[:n].mean(axis=1)[::-1], "valid")
    return int(np.argmax(np.abs(corr)))


def wait_for(wav: Path, timeout: float) -> None:
    """録音ファイルができて、大きさが変わらなくなるまで待つ。"""
    deadline = time.time() + timeout
    size = -1
    while time.time() < deadline:
        time.sleep(5)
        current = wav.stat().st_size if wav.exists() else -1
        if current > 1000 and current == size:
            return
        size = current
    raise SystemExit(f"録音が終わりませんでした: {wav}")


def time_scale(x: np.ndarray, rel: float, block: int = 1 << 15) -> np.ndarray:
    """x を (1 + rel) 倍の速さで読んだ波形を返す。rel はごく小さい値を想定している。

    半分ずつ重ねたブロックごとに、その位置でのずれ（サンプル未満）だけ位相を回して足し合わせる。
    """
    hop = block // 2
    window = signal.get_window("hann", block)[:, None]  # 半分ずらして足すと 1 になる
    padded = np.pad(x, ((hop, block), (0, 0)))
    out = np.zeros_like(padded)
    turn = 2j * np.pi * np.fft.rfftfreq(block)[:, None]
    for start in range(0, len(padded) - block + 1, hop):
        # このブロックの中心は、元の波形の start サンプル目
        spec = np.fft.rfft(padded[start : start + block], axis=0) * np.exp(turn * rel * start)
        out[start : start + block] += np.fft.irfft(spec, block, axis=0) * window
    return out[hop : hop + len(x)]


def compare(dry: np.ndarray, pre: np.ndarray, rate: int, bpm: float) -> tuple[float, float, float]:
    """計算したミックス dry と、Live の録音 pre を比べ、(ゲイン差 dB, 相関, 残差 dB) を返す。

    Live はテンポを単精度で持つ。倍精度で書いたテンポとの差のぶん、再生はごくわずかに速く
    または遅くなり、曲の終わりに向けてサンプル未満のずれが溜まる（159.0457… BPM、3 分半の曲で
    0.28 サンプル。録音とのずれの傾きがこの計算と一致することを確かめてある）。
    聞こえる大きさではないが、そのまま比べると残差が大きく出るので、計算側に同じずれを与える。
    """
    if rate != SR:  # Live のオーディオ設定のサンプルレートに合わせる
        g = int(np.gcd(rate, SR))
        dry = signal.resample_poly(dry, rate // g, SR // g, axis=0)
    expected = time_scale(dry, float(np.float32(bpm)) / bpm - 1.0)
    start = locate(expected, pre, rate)
    recorded = pre[start : start + len(expected)]
    expected = expected[: len(recorded)]
    # サンプルレート変換の実装差が出る最高域は比べない
    band = signal.butter(8, 16000, "lp", fs=rate, output="sos")
    a, b = signal.sosfiltfilt(band, expected, axis=0), signal.sosfiltfilt(band, recorded, axis=0)
    gain = float((a * b).sum() / (a * a).sum())
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    residual = 10 * np.log10(((b - gain * a) ** 2).mean() / (b**2).mean())
    return 20 * np.log10(abs(gain)), corr, float(residual)


def compare_clip(pre: np.ndarray, post: np.ndarray, rate: int, clip: tuple[float, float]) -> tuple[float, float]:
    """Saturator の手前の録音 pre に同じクリップをかけたものと、後ろの録音 post を比べ、(ゲイン差 dB, 相関) を返す。

    どちらも Live の中の同じ再生を録ったものなので、テンポのずれは関係しない。
    """
    want = hard_clip(pre * db(clip[0]), db(clip[1]))
    start = locate(post, want, rate)  # post は pre より後に録り始め、先に録り終わる
    want = want[start : start + len(post)]
    post = post[: len(want)]
    gain = float((want * post).sum() / (want * want).sum())
    return 20 * np.log10(abs(gain)), float(np.corrcoef(want.ravel(), post.ravel())[0, 1])


def main(folder: str) -> None:
    song, project, render = open_song(folder)
    title, n = song.TITLE, song.GRID.n
    live_set = project / f"{title}.als"
    seconds = n / SR + 2.5  # 録音する長さ
    if not quit_live():
        raise SystemExit("Live を終了できませんでした（未保存の変更があると終了しません）。"
                         "Live を閉じてから実行してください。")
    work = render / "capture"
    work.mkdir(parents=True, exist_ok=True)
    pre_wav, post_wav = work / "pre.wav", work / "post.wav"
    pre_wav.unlink(missing_ok=True)
    post_wav.unlink(missing_ok=True)
    make_recorder(work / "pre.amxd", pre_wav, seconds + 3.0, wait_ms=3500, controller=False)
    make_recorder(work / "post.amxd", post_wav, seconds, wait_ms=6000, controller=True)
    capture_set = project / f"{title} (capture).als"
    make_capture_set(live_set, capture_set, work / "pre.amxd", work / "post.amxd")

    subprocess.run(["open", "-a", LIVE, str(capture_set)], check=True)
    print(f"Live で再生・録音中（約 {seconds + 20:.0f} 秒）...")
    wait_for(pre_wav, seconds + 90)
    capture_set.unlink()

    dry = project_mix(live_set, n, song.GRID.beat)
    pre, rate = sf.read(pre_wav)
    post, _ = sf.read(post_wav)
    gain_db, corr, residual = compare(dry, pre, rate, song.GRID.bpm)
    clip = getattr(song, "CLIP", None)
    print(f"{'クリップ前' if clip else 'リミッター前'}: Live の再生 ÷ 計算したミックス = {gain_db:+.3f} dB / "
          f"相関 {corr:.6f} / 残差 {residual:.1f} dB")
    matched = corr >= 0.999 and abs(gain_db) <= 0.1
    if clip:
        clip_gain_db, clip_corr = compare_clip(pre, post, rate, clip)
        print(f"クリップ後: Live の出力 ÷ クリップ前の録音に同じクリップをかけたもの = {clip_gain_db:+.3f} dB / "
              f"相関 {clip_corr:.6f}")
        matched = matched and clip_corr >= 0.999 and abs(clip_gain_db) <= 0.1

    expected = master(song, dry)
    if rate != SR:
        g = int(np.gcd(rate, SR))
        expected = signal.resample_poly(expected, rate // g, SR // g, axis=0)
    start = locate(expected, post, rate)
    recorded = post[start : start + len(expected)]
    out = render / f"{title}.wav"
    sf.write(out, recorded, rate, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-b:a", "320k",
                    str(out.with_suffix(".mp3"))], check=True)
    print(f"Live のマスター出力: {out} / {len(recorded) / rate:.1f} 秒 / "
          f"ピーク {20 * np.log10(np.abs(recorded).max()):.2f} dBFS / 音量 {integrated(recorded):.1f} LUFS")

    if matched:
        shutil.rmtree(work)  # 一致しなかったときは、調べられるように録音を残す
    if quit_live():
        subprocess.run(["open", "-a", LIVE, str(live_set)], check=True)
        print(f"Live で開きました: {live_set}")
    else:
        print("Live を終了できませんでした。保存せずに閉じてから、完成したセットを開いてください。")
    if not matched:
        sys.exit("Live の再生が計算と一致しません。")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: uv run python capture.py songs/<曲のフォルダ>")
    main(sys.argv[1])
