"""道具の土台。入力の検査と、huitu の 1 関数を 1 つの道具にするための型を置く。

- 道具の引数は、数の列（list[float]）・文字の一覧・決まった選択肢だけにする
- huitu には配列だけを渡す。huitu は文字列を受け取るとファイルのパスとして読みに行くので、
  データの引数に文字列が届かないようにする
- 各道具は Kind として登録する。build() は検査を済ませ、描き方（Plan）を返す
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

# 1 列あたりの上限。これより多い列は、間引いてから渡してもらう
MAX_POINTS = 20_000
# 値の大きさの上限。これを超える値は、描画の途中で桁あふれを起こす
MAX_ABS = 1e30
# 重ねる系列・成分・区分の数の上限
MAX_SERIES = 40
# 2 次元の表（行列）のマス目の上限
MAX_CELLS = 400_000
# 等高線の本数の上限
MAX_CONTOUR_LEVELS = 200
# ラベル 1 つの長さの上限
MAX_LABEL = 120

Journal = Literal["default", "nature", "science", "acs", "rsc", "elsevier"]

# 色の一覧の名前を受ける引数。huitu の一覧にない名前は、描く前に断る
PaletteName = str


@dataclass(frozen=True)
class Plan:
    """検査を済ませた描き方。plot(ax, journal) は、ax が None なら自分で図を作る。"""

    plot: Callable[[Optional[Axes], str], Figure]
    summary: str


@dataclass(frozen=True)
class Kind:
    """huitu の 1 関数を包む道具の定義。"""

    name: str  # 道具の名前（例: xrd_plot）
    title: str  # 人が読む題
    huitu: str  # 包んでいる huitu の関数名（例: plot_xrd）
    build: Callable[..., Plan]  # 引数を検査して Plan を返す。説明は docstring に書く
    # 多パネルの図の 1 枚に入れられるか（自分で図を作る関数は入れられない）
    panel: bool = True


# ---------- 検査 ----------


def column(name: str, values: list[float]) -> np.ndarray:
    """1 列を数の配列にする。空・多すぎ・数でない値は、列の名前を添えて断る。"""
    if len(values) > MAX_POINTS:
        raise ValueError(f"{name} has {len(values)} points; the limit is {MAX_POINTS}")
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} is empty")
    _finite(name, arr)
    return arr


def optional_column(name: str, values: list[float]) -> Optional[np.ndarray]:
    """空の一覧は「指定なし」として None を返す。"""
    return column(name, values) if values else None


def _finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains a value that is not a finite number")
    if np.any(np.abs(arr) > MAX_ABS):
        raise ValueError(f"{name} contains a value larger than {MAX_ABS:g} in magnitude")


def number(name: str, value: float) -> float:
    if not math.isfinite(value) or abs(value) > MAX_ABS:
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def bounded(name: str, value: float, lo: float, hi: float) -> float:
    """描画の大きさに効く数（線の太さ・点の大きさなど）を、lo 以上 hi 以下に限る。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}, got {value:g}")
    return value


def same_length(**cols: np.ndarray) -> None:
    sizes = {k: int(v.size) for k, v in cols.items() if v is not None}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"columns differ in length: {sizes}")


def matrix(name: str, rows: list[list[float]]) -> np.ndarray:
    """2 次元の表（行の一覧）を配列にする。行の長さがそろっていないものは断る。"""
    if not rows:
        raise ValueError(f"{name} is empty")
    if len(rows) > MAX_POINTS:
        raise ValueError(f"{name} has {len(rows)} rows; the limit is {MAX_POINTS}")
    widths = {len(r) for r in rows}
    if len(widths) != 1 or 0 in widths:
        raise ValueError(f"{name} rows must all have the same, non-zero length")
    if len(rows) * next(iter(widths)) > MAX_CELLS:
        raise ValueError(f"{name} has more than {MAX_CELLS} cells")
    arr = np.asarray(rows, dtype=float)
    _finite(name, arr)
    return arr


def ascending_grid(
    z: np.ndarray, xs: Optional[np.ndarray], ys: Optional[np.ndarray]
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
    """表（行 = y、列 = x）を、x と y が小さい順になるよう並べ替える。

    huitu の operando 系（imshow で描くもの）は、軸の範囲を [最小, 最大] にとり、表の 1 行目を
    y の最小に置く。y が大きい順（例: 0, -0.3, -0.6 V）だと、行と目盛りが食い違った図になる。
    ここで並べ替えてから渡す。返す row_order・col_order は、行・列にそろえた別の列
    （電気化学の列・参照スペクトルなど）を同じ順に並べるのに使う。
    """
    row_order = np.argsort(ys, kind="stable") if ys is not None else np.arange(z.shape[0])
    col_order = np.argsort(xs, kind="stable") if xs is not None else np.arange(z.shape[1])
    z = z[np.ix_(row_order, col_order)]
    xs = xs[col_order] if xs is not None else None
    ys = ys[row_order] if ys is not None else None
    return z, xs, ys, row_order, col_order


def labels(name: str, values: list[str], count: Optional[int] = None) -> Optional[list[str]]:
    """ラベルの一覧。空なら None。count を渡すと、その数とそろっているかを確かめる。"""
    if not values:
        return None
    if len(values) > MAX_POINTS:
        raise ValueError(f"{name} has {len(values)} entries; the limit is {MAX_POINTS}")
    for v in values:
        text(name, v)
    if count is not None and len(values) != count:
        raise ValueError(f"{name} has {len(values)} entries but there are {count} series")
    return list(values)


def text(name: str, value: str) -> str:
    if len(value) > MAX_LABEL:
        raise ValueError(f"{name} is longer than {MAX_LABEL} characters")
    return value


def optional_text(name: str, value: str) -> Optional[str]:
    """空の文字列は「指定なし」として None を返す（huitu の既定の軸名を使う）。"""
    return text(name, value) if value else None


def palette(name: str) -> str:
    """huitu が持つ色の一覧の名前だけを受ける。"""
    import huitu

    if name not in huitu.list_palettes():
        raise ValueError(f"unknown palette {name!r}; see huitu.list_palettes()")
    return name


def axis_range(name: str, values: list[float]) -> Optional[tuple[float, float]]:
    """[最小, 最大] の 2 つの数。空なら None。"""
    if not values:
        return None
    if len(values) != 2:
        raise ValueError(f"{name} must be two numbers: [min, max]")
    lo, hi = (number(name, v) for v in values)
    if lo == hi:
        raise ValueError(f"{name} must span a range")
    return (lo, hi)


class Series(BaseModel):
    """One more series. Leave x empty to share the tool's x column."""

    model_config = ConfigDict(extra="forbid")

    y: list[float] = Field(description="Values of this series.")
    x: list[float] = Field(default=[], description="Own x values. Leave empty to share the tool's x column.")
    label: str = Field(default="", description="Legend label.")


def series_list(
    x: np.ndarray,
    y: np.ndarray,
    more: list[Series],
    first_label: str = "",
    x_name: str = "x",
    y_name: str = "y",
) -> tuple[list[np.ndarray], list[str]]:
    """主の列 (x, y) と、重ねる系列を 2 列の配列の一覧にする。ラベルも返す。"""
    if len(more) > MAX_SERIES:
        raise ValueError(f"more_series has {len(more)} entries; the limit is {MAX_SERIES}")
    same_length(**{x_name: x, y_name: y})
    out = [np.column_stack([x, y])]
    names = [text("label", first_label)]
    for i, s in enumerate(more):
        s = Series.model_validate(s)  # Python から辞書で呼ばれたとき
        sy = column(f"more_series[{i}].y", s.y)
        sx = column(f"more_series[{i}].x", s.x) if s.x else x
        if sx.size != sy.size:
            raise ValueError(f"more_series[{i}] x and y differ in length")
        out.append(np.column_stack([sx, sy]))
        names.append(text(f"more_series[{i}].label", s.label))
    return out, names


def legend_labels(names: list[str]) -> Optional[list[str]]:
    """全部空なら None（huitu に凡例を任せる）。一部だけ空なら番号で埋める。"""
    if not any(names):
        return None
    return [n or f"series {i + 1}" for i, n in enumerate(names)]


def one_or_many(arrays: list[np.ndarray]):
    """系列が 1 本ならその配列を、複数なら一覧を huitu に渡す。"""
    return arrays[0] if len(arrays) == 1 else arrays
