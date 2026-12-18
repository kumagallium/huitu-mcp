"""general の図。huitu.general を包む。

- huitu の描画関数は DataFrame を受けるものが多い。道具は名前つきの列で受け、
  ここで DataFrame を組んで渡す（データの位置に文字列は渡さない）
"""

from __future__ import annotations

from typing import Literal

import re

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from huitu_mcp.core import (
    MAX_SERIES,
    Kind,
    Plan,
    axis_range,
    bounded,
    column,
    labels,
    matrix,
    number,
    optional_column,
    optional_text,
    same_length,
    text,
)

# annot=true のとき、値を書き込めるマス目の数の上限
MAX_ANNOT_CELLS = 2_500
# 数の書式。符号・桁区切り・幅（0〜2 桁）・精度（0〜2 桁）・型だけを許す（例: .2g, .1f, ,d, .0%, 8.3e）
_FMT = re.compile(r"^[+\- ]?[,_]?(\d{1,2})?(\.\d{1,2})?[eEfFgG%d]$")

# ---------- 共通の部品 ----------


class Column(BaseModel):
    """A named column of numbers."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name of the column. It is shown in the legend or on the axis.")
    values: list[float] = Field(description="The numbers of this column.")


def _columns(arg: str, cols: list[Column], reserved: tuple[str, ...] = ()) -> list[tuple[str, np.ndarray]]:
    """名前つきの列を検査して (名前, 配列) の一覧にする。名前の重複・空の名前は断る。"""
    if not cols:
        raise ValueError(f"{arg} is empty")
    if len(cols) > MAX_SERIES:
        raise ValueError(f"{arg} has {len(cols)} entries; the limit is {MAX_SERIES}")
    out: list[tuple[str, np.ndarray]] = []
    seen = set(reserved)
    for i, c in enumerate(cols):
        name = text(f"{arg}[{i}].name", c.name)
        if not name:
            raise ValueError(f"{arg}[{i}].name is empty")
        if name in seen:
            raise ValueError(f"{arg} has a duplicate column name {name!r}")
        seen.add(name)
        out.append((name, column(f"{arg}[{i}] ({name})", c.values)))
    return out


def _unique_names(arg: str, names: list[str]) -> list[str]:
    """ラベルの一覧。空の名前・重複は断る。"""
    got = labels(arg, names) or []
    if len(set(got)) != len(got) or any(not n for n in got):
        raise ValueError(f"{arg} must be unique and non-empty")
    return got


def _cmap_name(name: str) -> str:
    """huitu の色の一覧の名前か、matplotlib の cmap 名だけを受ける。"""
    import huitu
    from matplotlib import colormaps

    text("cmap", name)
    key = name.lower()
    if key in huitu.list_palettes() or name in colormaps:
        return name
    raise ValueError(f"unknown cmap {name!r}; use a name from huitu.list_palettes() or a matplotlib colormap")


def _number_format(fmt: str) -> str:
    """数の書式を正規表現で限る（format() を試しに走らせると、幅に大きな数を入れて重くできる）。"""
    if not isinstance(fmt, str) or len(fmt) > 12 or not _FMT.fullmatch(fmt):
        raise ValueError(
            f"fmt {fmt!r} is not an accepted number format; use for example '.2g', '.1f', ',d', '.0%' or '8.3e'"
        )
    return fmt


def _int_in(name: str, value: int, lo: int, hi: int) -> int:
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be {lo} to {hi}")
    return int(value)


# ---------- bar ----------


def bar(
    categories: list[str],
    groups: list[Column],
    stacked: bool = False,
    width: float = 0.8,
    xlabel: str = "",
    ylabel: str = "",
) -> Plan:
    """Draw a grouped bar chart (or a stacked one). Each entry of groups is one bar series
    with its own name, shown in the legend.

    categories (the labels along the x axis) and groups are required. Every group's values
    must have one number per category. stacked=true stacks the groups on top of each other
    instead of placing them side by side. width is the total width of one category, 0 to 1.
    xlabel and ylabel are axis titles; leave empty for none. Returns a PNG image.
    """
    import huitu

    cats = labels("categories", categories)
    if not cats:
        raise ValueError("categories is empty")
    cols = _columns("groups", groups)
    for name, arr in cols:
        if arr.size != len(cats):
            raise ValueError(f"groups column {name!r} has {arr.size} values but there are {len(cats)} categories")
    w = number("width", width)
    if not 0 < w <= 1:
        raise ValueError("width must be above 0 and at most 1")
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)
    # 先頭の列（カテゴリ）の名前が系列名とぶつからないように選ぶ
    names = {n for n, _ in cols}
    cat_key = next(k for k in ("category", "_category", "__category") if k not in names)
    df = pd.DataFrame({cat_key: cats, **{n: a for n, a in cols}})

    def plot(ax, journal):
        fig, _ = huitu.plot_bar(df, ax=ax, journal=journal, stacked=stacked, width=w, xlabel=xl, ylabel=yl)
        return fig

    return Plan(plot, f"Bar chart, {len(cats)} categories, {len(cols)} group(s)" + (", stacked." if stacked else "."))


# ---------- scatter ----------


def scatter(
    x: list[float],
    y: list[float],
    yerr: list[float] = [],  # noqa: B006
    xerr: list[float] = [],  # noqa: B006
    fit: bool = False,
    xlabel: str = "",
    ylabel: str = "",
    label: str = "",
) -> Plan:
    """Draw a scatter plot. Optionally add error bars and a linear regression line with its
    95 % confidence band.

    x and y are required and must have the same length. yerr and xerr, if given, are symmetric
    error sizes (not negative) and must have that length too. fit=true overlays a straight-line
    fit (weighted by 1/yerr when yerr is given, so yerr must then be above zero) and needs at
    least 2 points with different x values. label names the points in the legend.
    xlabel and ylabel are axis titles; leave empty for none. Returns a PNG image.
    """
    import huitu

    xs = column("x", x)
    ys = column("y", y)
    ye = optional_column("yerr", yerr)
    xe = optional_column("xerr", xerr)
    same_length(x=xs, y=ys, yerr=ye, xerr=xe)
    for n, e in (("yerr", ye), ("xerr", xe)):
        if e is not None and np.any(e < 0):
            raise ValueError(f"{n} must not be negative")
    if fit:
        if xs.size < 2 or np.ptp(xs) == 0:
            raise ValueError("fit needs at least 2 points with different x values")
        if ye is not None and np.any(ye <= 0):
            raise ValueError("fit weights by 1/yerr, so every yerr must be above zero")
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)
    lab = optional_text("label", label)
    data = np.column_stack([xs, ys])

    def plot(ax, journal):
        fig, _ = huitu.plot_scatter(
            data, ax=ax, journal=journal, yerr=ye, xerr=xe, fit=fit, xlabel=xl, ylabel=yl, label=lab
        )
        return fig

    return Plan(plot, f"Scatter plot, {xs.size} points" + (", with linear fit." if fit else "."))


# ---------- line ----------


def line(
    x: list[float],
    series: list[Column],
    x_name: str = "x",
    right_axis: list[str] = [],  # noqa: B006
    xlabel: str = "",
    ylabel: str = "",
    ylabel_right: str = "",
) -> Plan:
    """Draw one line per series against a shared x column, optionally with a second y axis on
    the right for some of the series.

    x and series are required. Every series' values must have the same length as x. Each
    series has a name, shown in the legend; names must be unique. right_axis lists the names
    of the series to draw against the right-hand y axis (the two axes then get different
    colors). x_name is the name of the x column and is the default x axis title.
    xlabel overrides it. ylabel and ylabel_right are the left and right y axis titles.
    Returns a PNG image.
    """
    import huitu

    xname = text("x_name", x_name)
    if not xname:
        raise ValueError("x_name is empty")
    xs = column("x", x)
    cols = _columns("series", series, reserved=(xname,))
    for name, arr in cols:
        same_length(x=xs, **{name: arr})
    twin = _unique_names("right_axis", right_axis) if right_axis else []
    unknown = [t for t in twin if t not in {n for n, _ in cols}]
    if unknown:
        raise ValueError(f"right_axis names {unknown} are not in series")
    xl, yl, yr = text("xlabel", xlabel), text("ylabel", ylabel), text("ylabel_right", ylabel_right)
    df = pd.DataFrame({xname: xs, **{n: a for n, a in cols}})

    def plot(ax, journal):
        fig, _ = huitu.plot_line(
            df, ax=ax, journal=journal, twin_cols=twin or None, xlabel=xl, ylabel=yl, ylabel_right=yr
        )
        return fig

    return Plan(plot, f"Line plot, {len(cols)} series" + (f", {len(twin)} on the right axis." if twin else "."))


# ---------- heatmap ----------


def heatmap(
    values: list[list[float]],
    row_labels: list[str] = [],  # noqa: B006
    column_labels: list[str] = [],  # noqa: B006
    mode: Literal["heatmap", "contour", "contourf"] = "heatmap",
    cmap: str = "viridis",
    annot: bool = False,
    fmt: str = ".2g",
    cbar_label: str = "",
    xlabel: str = "",
    ylabel: str = "",
    center: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw a 2-D table of numbers as a heatmap, contour lines or filled contours, with a color bar.

    values is a list of rows, all of the same length (contour modes need at least 2 rows and
    2 columns). row_labels and column_labels, if given, must have one entry per row and per
    column; otherwise the cells are numbered. mode is heatmap, contour or contourf. cmap is a
    huitu palette name or a matplotlib colormap name. annot=true prints each cell's value
    (heatmap mode only, at most 2,500 cells) using fmt, a Python number format such as ".2g":
    an optional sign, an optional "," or "_", an optional width (up to 99), an optional "." with a
    precision (up to 99) and a type, one of e E f F g G % d. cbar_label, xlabel and
    ylabel are titles; leave empty for none. center is empty or one number: with it the colors
    diverge around that value (with 0 the range is symmetric).
    Returns a PNG image.
    """
    import huitu

    mat = matrix("values", values)
    rows = labels("row_labels", row_labels, mat.shape[0])
    cols = labels("column_labels", column_labels, mat.shape[1])
    if mode != "heatmap" and min(mat.shape) < 2:
        raise ValueError("contour modes need at least 2 rows and 2 columns")
    cm = _cmap_name(cmap)
    if annot and mat.size > MAX_ANNOT_CELLS:
        raise ValueError(
            f"annot=true writes a value in every cell; the table has {mat.size} cells and the limit is {MAX_ANNOT_CELLS}"
        )
    fm = _number_format(fmt)
    cb, xl, yl = optional_text("cbar_label", cbar_label), optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)
    if len(center) > 1:
        raise ValueError("center must be empty or one number")
    ctr = number("center", center[0]) if center else None
    df = pd.DataFrame(mat, index=rows, columns=cols)

    def plot(ax, journal):
        fig, _ = huitu.plot_heatmap(
            df, ax=ax, journal=journal, mode=mode, cmap=cm, annot=annot, fmt=fm,
            cbar_label=cb, xlabel=xl, ylabel=yl, center=ctr,
        )
        return fig

    return Plan(plot, f"Heatmap ({mode}), {mat.shape[0]} rows by {mat.shape[1]} columns.")


# ---------- box / violin ----------


def box_violin(
    groups: list[Column] = [],  # noqa: B006
    values: list[float] = [],  # noqa: B006
    group_labels: list[str] = [],  # noqa: B006
    kind: Literal["box", "violin"] = "box",
    xlabel: str = "",
    ylabel: str = "",
) -> Plan:
    """Draw a box plot or a violin plot, one box per group. Give the data in one of two forms.

    Wide form: groups, a list of named columns, one per box; the columns may differ in length.
    Long form: values (all the numbers) and group_labels (the group of each number, same
    length as values); the boxes follow the order in which the groups first appear.
    Use exactly one of the two forms. kind is box or violin; a violin needs at least 2 numbers
    in every group. xlabel and ylabel are axis titles; leave empty for none. Returns a PNG image.
    """
    import huitu

    if bool(groups) == bool(values or group_labels):
        raise ValueError("give either groups (wide form) or values with group_labels (long form), not both or neither")
    if groups:
        cols = _columns("groups", groups)
        names = [n for n, _ in cols]
        vals = np.concatenate([a for _, a in cols])
        grp = [n for n, a in cols for _ in range(a.size)]
    else:
        vals = column("values", values)
        grp = labels("group_labels", group_labels) or []
        same_length(values=vals, group_labels=np.empty(len(grp)))
        if any(not g for g in grp):
            raise ValueError("group_labels must not contain an empty label")
        names = list(dict.fromkeys(grp))
        if len(names) > MAX_SERIES:
            raise ValueError(f"there are {len(names)} groups; the limit is {MAX_SERIES}")
    if kind == "violin":
        counts = pd.Series(grp).value_counts()
        small = [str(g) for g in names if counts[g] < 2]
        if small:
            raise ValueError(f"a violin needs at least 2 numbers per group; too few in {small}")
    xl, yl = text("xlabel", xlabel), text("ylabel", ylabel)
    df = pd.DataFrame({"group": grp, "value": vals})

    def plot(ax, journal):
        # 長い形式に統一して渡す。名前が付いたまま、長さの違う群も描ける。
        # 軸名は空でも明示する（None だと huitu が列の名前を軸名にしてしまう）
        fig, _ = huitu.plot_box_violin(
            df, ax=ax, journal=journal, kind=kind, x="group", y="value", xlabel=xl, ylabel=yl
        )
        return fig

    return Plan(plot, f"{kind.capitalize()} plot, {len(names)} group(s).")


# ---------- radar ----------


def radar(
    categories: list[str],
    samples: list[Column],
    normalize: Literal["per_axis", "global", "none"] = "per_axis",
    fill_alpha: float = 0.2,
) -> Plan:
    """Draw a radar (spider) chart that compares several samples across several axes.

    categories are the names of the axes (at least 3, unique). samples is a list of named
    columns, one polygon each; every sample must have one number per category. normalize
    scales the values: per_axis (each axis to 0-1, the default), global (everything to 0-1
    together) or none (as given). fill_alpha is the opacity of the filled polygons, 0 to 1.
    Cannot be a panel of a multi-panel figure, because it needs a polar axis. Returns a PNG image.
    """
    import huitu

    cats = _unique_names("categories", categories)
    if len(cats) < 3:
        raise ValueError("a radar chart needs at least 3 categories")
    cols = _columns("samples", samples)
    for name, arr in cols:
        if arr.size != len(cats):
            raise ValueError(f"samples column {name!r} has {arr.size} values but there are {len(cats)} categories")
    alpha = number("fill_alpha", fill_alpha)
    if not 0 <= alpha <= 1:
        raise ValueError("fill_alpha must be 0 to 1")
    norm = None if normalize == "none" else normalize
    df = pd.DataFrame(np.vstack([a for _, a in cols]), index=[n for n, _ in cols], columns=cats)

    def plot(ax, journal):
        fig, _ = huitu.plot_radar(df, journal=journal, normalize=norm, fill_alpha=alpha)
        return fig

    return Plan(plot, f"Radar chart, {len(cols)} sample(s), {len(cats)} axes.")


# ---------- density ----------


def density(
    x: list[float],
    y: list[float],
    kind: Literal["kde", "hex", "scatter_kde"] = "kde",
    cmap: str = "crameri-batlow",
    levels: int = 12,
    gridsize: int = 50,
    bandwidth: float = 0.0,
    marginal: bool = False,
    scatter_alpha: float = 0.3,
    xlabel: str = "",
    ylabel: str = "",
) -> Plan:
    """Draw a 2-D density plot that shows where points concentrate.

    x and y are required, must have the same length and at least 3 points. kind is kde (filled
    contours from a kernel density estimate), hex (hexagonal bins) or scatter_kde (translucent
    points with density contour lines). cmap is a huitu palette name or a matplotlib colormap name.
    levels (1-100) is the number of contour levels for the kde kinds; gridsize (2-200) is the
    hexbin resolution for hex. bandwidth is the kde smoothing factor; 0 (the default) lets
    huitu choose it by Scott's rule. scatter_alpha (0-1) is the point opacity for scatter_kde.
    marginal=true adds histograms above and to the right; with marginal=true it cannot be a panel
    of a multi-panel figure, because it builds its own layout. xlabel and ylabel are axis titles; leave empty for none. Returns a PNG image.
    """
    import huitu

    xs = column("x", x)
    ys = column("y", y)
    same_length(x=xs, y=ys)
    if xs.size < 3:
        raise ValueError("a density plot needs at least 3 points")
    cm = _cmap_name(cmap)
    lv = _int_in("levels", levels, 1, 100)
    gs = _int_in("gridsize", gridsize, 2, 200)
    bw = bounded("bandwidth", bandwidth, 0, 100)
    alpha = number("scatter_alpha", scatter_alpha)
    if not 0 <= alpha <= 1:
        raise ValueError("scatter_alpha must be 0 to 1")
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)

    def plot(ax, journal):
        # 周辺分布は huitu が自分で軸を足して組むので、並べた図の 1 枚には収まらない
        if marginal and ax is not None:
            raise ValueError("marginal=true cannot be used inside multi_panel_figure")
        fig, _ = huitu.plot_density(
            xs, ys, ax=ax, journal=journal, kind=kind, cmap=cm, levels=lv, gridsize=gs,
            bw_method=bw or None,
            marginal=marginal,
            scatter_alpha=alpha, xlabel=xl, ylabel=yl,
        )
        return fig

    return Plan(plot, f"Density plot ({kind}), {xs.size} points.")


# ---------- shap ----------


def shap(
    shap_values: list[list[float]],
    feature_names: list[str],
    feature_values: list[list[float]] = [],  # noqa: B006
    kind: Literal["beeswarm", "bar", "dependence"] = "beeswarm",
    max_features: int = 10,
    dependence_feature: str = "",
    dependence_interaction: str = "",
    cmap: str = "crameri-roma",
) -> Plan:
    """Draw a SHAP-style explanation plot from SHAP values you have already computed.

    shap_values is a list of rows (one per sample), each with one number per feature.
    feature_names has one unique name per feature. feature_values, if given, has the same
    shape as shap_values and holds the raw feature values; it colors the beeswarm and is
    required for kind dependence. kind is beeswarm (one dot per sample), bar (mean absolute
    SHAP value) or dependence (one feature's SHAP value against its value). max_features is how
    many of the most important features bar and beeswarm show. dependence_feature, a name from
    feature_names, is required for dependence. dependence_interaction, also a name, colors the
    dependence plot by another feature. cmap is a huitu palette name or a matplotlib colormap
    name.
    Returns a PNG image.
    """
    import huitu

    sv = matrix("shap_values", shap_values)
    names = _unique_names("feature_names", feature_names)
    if len(names) != sv.shape[1]:
        raise ValueError(f"feature_names has {len(names)} entries but shap_values has {sv.shape[1]} columns")
    fv = matrix("feature_values", feature_values) if feature_values else None
    if fv is not None and fv.shape != sv.shape:
        raise ValueError("feature_values must have the same shape as shap_values")
    mf = _int_in("max_features", max_features, 1, 1000)
    cm = _cmap_name(cmap)
    dep = optional_text("dependence_feature", dependence_feature)
    inter = optional_text("dependence_interaction", dependence_interaction)
    for n, v in (("dependence_feature", dep), ("dependence_interaction", inter)):
        if v is not None and v not in names:
            raise ValueError(f"{n} {v!r} is not in feature_names")
    if kind == "dependence":
        if dep is None:
            raise ValueError("dependence_feature is required for kind dependence")
        if fv is None:
            raise ValueError("feature_values is required for kind dependence")

    def plot(ax, journal):
        fig, _ = huitu.plot_shap(
            sv, names, feature_values=fv, ax=ax, journal=journal, kind=kind, max_features=mf,
            dependence_feature=dep, dependence_interaction=inter, cmap=cm,
        )
        return fig

    return Plan(plot, f"SHAP {kind} plot, {sv.shape[0]} samples, {sv.shape[1]} features.")


KINDS = [
    Kind("bar_plot", "Bar chart", "plot_bar", bar),
    Kind("scatter_plot", "Scatter plot", "plot_scatter", scatter),
    Kind("line_plot", "Line plot", "plot_line", line),
    Kind("heatmap_plot", "Heatmap / contour", "plot_heatmap", heatmap),
    Kind("box_violin_plot", "Box / violin plot", "plot_box_violin", box_violin),
    Kind("radar_plot", "Radar chart", "plot_radar", radar, panel=False),
    Kind("density_plot", "2-D density plot", "plot_density", density),
    Kind("shap_plot", "SHAP plot", "plot_shap", shap),
]
