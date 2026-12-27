"""小節と拍の格子、ステムを組み立てる道具、build.py に渡すトラックの定義。"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from dsp import SR, add, stereo


class Part(NamedTuple):
    """Live の 1 トラックになるパート。"""

    name: str
    render: Callable[[], np.ndarray]  # 曲全体の長さのステレオ波形 (n, 2) を返す
    loudness: float  # 基準区間での目標音量（LUFS 相当）。パート同士の差だけが効く
    ref: tuple[int, int]  # 基準区間（小節）。その音が鳴り続けている場面を選ぶ
    color: int  # Live の色番号。見た目だけに効く
    tile: int  # クリップを区切る小節数。繰り返しの単位に合わせる（4 小節のループなら 4）


def bars(*ranges: tuple[int, int]) -> list[int]:
    """(開始, 終了) の小節範囲を小節番号の並びにする。終了の小節は含まない。"""
    return [b for a, z in ranges for b in range(a, z)]


class Grid:
    """テンポと長さから決まる、サンプル単位の格子。拍子は 4/4、テンポは一定。

    1 拍のサンプル数を 12 の倍数に丸めるので、16 分音符と 3 連符がサンプルの境目に乗る。
    そのぶん実際のテンポ bpm は指定からわずかにずれることがある（140 → 140.02 など）。
    """

    def __init__(self, bpm: float, bars: int, tail: int = 4):
        self.beat = round(SR * 60 / bpm / 12) * 12  # 1 拍のサンプル数
        self.bpm = SR * 60 / self.beat  # Live のセットに設定するテンポ
        self.s16 = self.beat // 4
        self.bar = self.beat * 4
        self.bars = bars  # 曲本体の小節数
        self.tail = tail  # 最後の余韻のための小節数
        self.n = (bars + tail) * self.bar  # ステムの長さ（サンプル）

    def automate(self, points: list[tuple[float, float]], log: bool = False) -> np.ndarray:
        """(小節, 値) の折れ線を曲全体のサンプル列にする。"""
        xs = np.array([p[0] for p in points]) * self.bar
        ys = np.array([p[1] for p in points], dtype=float)
        t = np.arange(self.n)
        if log:
            return np.exp(np.interp(t, xs, np.log(ys)))
        return np.interp(t, xs, ys)

    def place(self, segments: list[np.ndarray], bar_list: list[int]) -> np.ndarray:
        """小節ごとの素材を指定の小節に置く。

        素材は 1 小節より長くてよく、はみ出した余韻は次の小節に重なる。
        どの素材を使うかは曲頭からの小節番号で決まる。
        """
        out = np.zeros((self.n, 2))
        for b in bar_list:
            add(out, stereo(segments[b % len(segments)]), b * self.bar)
        return out

    def split(self, loop: np.ndarray) -> list[np.ndarray]:
        """小節単位の長さを持つループを 1 小節ずつに分ける。"""
        return [loop[i : i + self.bar] for i in range(0, len(loop), self.bar)]
