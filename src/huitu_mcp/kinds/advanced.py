"""advanced の図（分布・比較・構成比・時系列・operando）。huitu.pro の関数を包む。"""

from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib.colors import is_color_like
from pydantic import BaseModel, ConfigDict, Field

from huitu_mcp import core
from huitu_mcp.core import (
    MAX_CONTOUR_LEVELS,
    MAX_POINTS,
    MAX_SERIES,
    Kind,
    Plan,
    Series,
    column,
    legend_labels,
    matrix,
    number,
    optional_text,
    same_length,
    series_list,
    text,
)


class NamedValues(BaseModel):
    """One named column of numbers: a series, a curve or a table column."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Name of this series. Names must be unique within the tool call.")
    values: list[float] = Field(description="The numbers of this series.")


# ---------- 共通の検査 ----------


def _color(name: str, value: str) -> str:
    """単色の指定。matplotlib が色として読めないものは断る。"""
    if not isinstance(value, str) or not is_color_like(value):
        raise ValueError(f"{name} is not a valid color: {value!r}")
    return value


def _optional_color(name: str, value: str):
    return _color(name, value) if value else None


def _in_range(name: str, value: float, lo: float, hi: float) -> float:
    v = number(name, value)
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return v


def _int_in(name: str, value: int, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return int(value)


def _named(
    arg: str,
    items: list[NamedValues],
    length: int | None = None,
    min_count: int = 1,
) -> dict[str, np.ndarray]:
    """名前つきの系列の一覧を、順序を保った dict にする。重複・空の名前・長さ違いは断る。"""
    # Python から辞書で呼ばれたときも同じ型で扱う
    items = [NamedValues.model_validate(it) for it in items]
    if len(items) < min_count:
        raise ValueError(f"{arg} needs at least {min_count} entr{'y' if min_count == 1 else 'ies'}")
    if len(items) > MAX_SERIES:
        raise ValueError(f"{arg} has {len(items)} entries; the limit is {MAX_SERIES}")
    out: dict[str, np.ndarray] = {}
    for i, it in enumerate(items):
        nm = text(f"{arg}[{i}].name", it.name)
        if not nm:
            raise ValueError(f"{arg}[{i}].name is empty")
        if nm in out:
            raise ValueError(f"{arg} has a duplicate name {nm!r}")
        out[nm] = column(f"{arg}[{i}] ({nm}).values", it.values)
    sizes = {k: int(v.size) for k, v in out.items()}
    if length is not None and any(s != length for s in sizes.values()):
        raise ValueError(f"{arg} must all have {length} values: {sizes}")
    if length is None and len(set(sizes.values())) > 1:
        raise ValueError(f"{arg} differ in length: {sizes}")
    return out


def _x_labels(values: list[str], n: int) -> list[str]:
    xl = core.labels("x_labels", values)
    if xl is None or len(xl) < 2:
        raise ValueError("x_labels needs at least two entries")
    if len(xl) != n:
        raise ValueError(f"x_labels has {len(xl)} entries but each series has {n} values")
    return xl


def _highlight(names: list[str], highlight: list[str]):
    if not highlight:
        return None
    for h in highlight:
        if h not in names:
            raise ValueError(f"highlight {h!r} is not a series name")
    return list(highlight)


def _heat(data: list[list[float]], x: list[float], y: list[float]):
    """operando の表（行 = 摂動の各点のスペクトル）と x（表の列数）・y（行数）をそろえる。"""
    z = matrix("data", data)
    m, n = z.shape
    xs = column("x", x) if x else None
    ys = column("y", y) if y else None
    if xs is not None and xs.size != n:
        raise ValueError(f"x must have {n} values (one per column of data) but has {xs.size}")
    if ys is not None and ys.size != m:
        raise ValueError(f"y must have {m} values (one per row of data) but has {ys.size}")
    return z, xs, ys


def _figsize(value: list[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError("figsize must be two numbers: [width, height] in inches")
    w, h = (_in_range("figsize", v, 1.0, 30.0) for v in value)
    return (w, h)


# ---------- 分布・比較 ----------


def ridgeline(
    distributions: list[list[float]],
    labels: list[str] = [],  # noqa: B006
    palette: str = "met-hiroshige",
    overlap: float = 0.7,
    bw: float = 0.0,
    fill: bool = True,
    line_color: str = "",
    show_points: bool = False,
    xlabel: str = "",
) -> Plan:
    """Draw a ridgeline (joyplot): one smoothed density curve (kernel density estimate) per row,
    stacked and overlapping. The first row is drawn at the top.

    distributions is required: one list of raw values per row (rows may differ in length; a row
    needs at least 2 values to get a curve). labels, if given, has one name per row, otherwise
    rows are named "row 1", "row 2", ... palette is a huitu palette sampled evenly across
    rows. overlap is 0 (rows never overlap) to 0.95 (heavy overlap). bw is the kernel bandwidth
    factor; 0 chooses it automatically. fill colors under each curve, line_color is a single
    outline color (empty = dark gray), show_points marks the raw values on each baseline.
    xlabel is the x axis label. Returns a PNG image.
    """
    import huitu

    if not distributions:
        raise ValueError("distributions is empty")
    if len(distributions) > MAX_SERIES:
        raise ValueError(f"distributions has {len(distributions)} rows; the limit is {MAX_SERIES}")
    rows = [column(f"distributions[{i}]", d) for i, d in enumerate(distributions)]
    names = core.labels("labels", labels, len(rows))
    pal = core.palette(palette)
    ov = _in_range("overlap", overlap, 0.0, 0.95)
    bandwidth = core.bounded("bw", bw, 0, 100) or None
    lc = _optional_color("line_color", line_color)
    xl = optional_text("xlabel", xlabel)

    def plot(ax, journal):
        fig, _ = huitu.plot_ridgeline(
            rows, labels=names, ax=ax, journal=journal, palette=pal, overlap=ov, bw=bandwidth,
            fill=fill, line_color=lc, show_points=show_points, xlabel=xl,
        )
        return fig

    return Plan(plot, f"Ridgeline plot, {len(rows)} row(s).")


def dumbbell(
    categories: list[str],
    start: list[float],
    end: list[float],
    start_color: str = "#8491B4",
    end_color: str = "#E64B35",
    start_label: str = "before",
    end_label: str = "after",
    connector_color: str = "#BBBBBB",
    marker_size: int = 60,
    sort_by: Literal["delta", "start", "end", "none"] = "delta",
    xlabel: str = "",
) -> Plan:
    """Draw a dumbbell chart: for each category a start dot and an end dot joined by a line,
    to show the gap between two values (before and after, two conditions).

    categories, start and end are required and must have the same length (one entry per
    category). start_label and end_label name the two dots in the legend. start_color,
    end_color and connector_color are single colors. marker_size is the dot area in points
    squared. sort_by orders the categories from the top: "delta" (end minus start, smallest
    first, the default), "start", "end", or "none" (keep the given order). xlabel is the x axis
    label. Returns a PNG image.
    """
    import huitu

    cats = core.labels("categories", categories)
    if cats is None:
        raise ValueError("categories is empty")
    s = column("start", start)
    e = column("end", end)
    same_length(start=s, end=e)
    if len(cats) != s.size:
        raise ValueError(f"categories has {len(cats)} entries but start has {s.size} values")
    sc = _color("start_color", start_color)
    ec = _color("end_color", end_color)
    cc = _color("connector_color", connector_color)
    sl = text("start_label", start_label)
    el = text("end_label", end_label)
    ms = _int_in("marker_size", marker_size, 1, 2000)
    xl = optional_text("xlabel", xlabel)
    sort = None if sort_by == "none" else sort_by

    def plot(ax, journal):
        fig, _ = huitu.plot_dumbbell(
            cats, s, e, ax=ax, journal=journal, start_color=sc, end_color=ec, start_label=sl,
            end_label=el, connector_color=cc, marker_size=ms, sort_by=sort, xlabel=xl,
        )
        return fig

    return Plan(plot, f"Dumbbell chart, {len(cats)} categories.")


def slope(
    data: list[NamedValues],
    x_labels: list[str],
    palette: str = "ggsci-npg",
    highlight: list[str] = [],  # noqa: B006
    muted_color: str = "#C8C8C8",
    linewidth: float = 1.2,
    marker_size: int = 40,
    annotate_ends: bool = True,
    ylabel: str = "",
) -> Plan:
    """Draw a slope chart: one line per series across a few categorical x positions
    (for example before / after, or a few time points), to show change in value.

    data is required: a list of named series, each with a name and one value per x position.
    x_labels is required: at least two position names, and every series must have exactly that
    many values. highlight lists series names drawn in palette colors; all others are drawn in
    muted_color (empty = color every series). palette is a huitu palette. linewidth is the
    line width in points, marker_size the dot area in points squared. annotate_ends writes the
    series name at the right end of each highlighted line. ylabel is the y axis label.
    Returns a PNG image.
    """
    import huitu

    n = len(NamedValues.model_validate(data[0]).values) if data else 0
    series = _named("data", data, length=n)
    xl = _x_labels(x_labels, n)
    pal = core.palette(palette)
    hl = _highlight(list(series), highlight)
    mc = _color("muted_color", muted_color)
    lw = core.bounded("linewidth", linewidth, 0, 20)
    ms = _int_in("marker_size", marker_size, 1, 2000)
    yl = optional_text("ylabel", ylabel)

    def plot(ax, journal):
        fig, _ = huitu.plot_slope(
            dict(series), xl, ax=ax, journal=journal, palette=pal, highlight=hl, muted_color=mc,
            linewidth=lw, marker_size=ms, annotate_ends=annotate_ends, ylabel=yl,
        )
        return fig

    return Plan(plot, f"Slope chart, {len(series)} series at {n} positions.")


def bump(
    data: list[NamedValues],
    x_labels: list[str],
    palette: str = "met-archambault",
    higher_is_better: bool = True,
    linewidth: float = 1.6,
    marker_size: int = 70,
    annotate_ends: bool = True,
) -> Plan:
    """Draw a bump chart: how the rank of each series changes across periods. Values are
    converted to a rank within each period (1 = best, shown at the top) and the rank paths drawn.

    data is required: a list of named series, each with one value per period. x_labels is
    required: at least two period names, and every series must have exactly that many values.
    higher_is_better ranks the largest value first; set it to false when a smaller value is
    better. palette is a huitu palette. linewidth is the line width in points, marker_size
    the dot area in points squared. annotate_ends writes the series name at both ends of each
    line. Returns a PNG image.
    """
    import huitu

    n = len(NamedValues.model_validate(data[0]).values) if data else 0
    series = _named("data", data, length=n)
    xl = _x_labels(x_labels, n)
    pal = core.palette(palette)
    lw = core.bounded("linewidth", linewidth, 0, 20)
    ms = _int_in("marker_size", marker_size, 1, 2000)

    def plot(ax, journal):
        fig, _ = huitu.plot_bump(
            dict(series), xl, ax=ax, journal=journal, palette=pal,
            higher_is_better=higher_is_better, linewidth=lw, marker_size=ms,
            annotate_ends=annotate_ends,
        )
        return fig

    return Plan(plot, f"Bump chart, {len(series)} series over {n} periods.")


def parallel_coordinates(
    columns: list[NamedValues],
    color_by: str = "",
    group_labels: list[str] = [],  # noqa: B006
    palette: str = "ggsci-nejm",
    alpha: float = 0.7,
    linewidth: float = 1.0,
    normalize: bool = True,
) -> Plan:
    """Draw a parallel-coordinates plot: each named column becomes a vertical axis and each
    row (sample) becomes one polyline across the axes, in the order given.

    columns is required: at least two named columns of numbers, all with the same length
    (one value per row). To color the lines, give one of two things (not both). color_by names
    one of the columns: that column is removed from the axes and its values color the lines
    on a gradient. group_labels has one category name per row: lines get one palette color per
    distinct name, with a legend. With neither, all lines share one color. After removing the
    color_by column at least two columns must remain. palette is a huitu palette. alpha
    is line opacity 0-1, linewidth the line width in points. normalize scales each axis to 0-1
    (otherwise raw values share one axis). Returns a PNG image.
    """
    import huitu
    import pandas as pd

    cols = _named("columns", columns, min_count=2)
    rows = next(iter(cols.values())).size
    if color_by and group_labels:
        raise ValueError("give either color_by or group_labels, not both")
    if color_by and color_by not in cols:
        raise ValueError(f"color_by {color_by!r} is not a column name")
    if len(cols) - (1 if color_by else 0) < 2:
        raise ValueError("at least two columns must remain after removing the color_by column")
    groups = None
    if group_labels:
        if len(group_labels) != rows:
            raise ValueError(f"group_labels has {len(group_labels)} entries but columns have {rows} rows")
        groups = [text("group_labels", g) for g in group_labels]
        if "__group__" in cols:
            raise ValueError("a column may not be named '__group__'")
    pal = core.palette(palette)
    a = _in_range("alpha", alpha, 0.0, 1.0)
    lw = core.bounded("linewidth", linewidth, 0, 20)

    def plot(ax, journal):
        # DataFrame は自分で組む（huitu にはデータの位置にファイルのパスを渡さない）
        df = pd.DataFrame({k: v for k, v in cols.items()})
        by = color_by or None
        if groups is not None:
            df["__group__"] = groups
            by = "__group__"
        fig, _ = huitu.plot_parallel(
            df, color_by=by, ax=ax, journal=journal, palette=pal, alpha=a, linewidth=lw,
            normalize=normalize,
        )
        return fig

    return Plan(plot, f"Parallel coordinates, {len(cols)} columns, {rows} rows.")


# ---------- 構成・時系列 ----------


def waffle(
    values: list[float],
    labels: list[str] = [],  # noqa: B006
    rows: int = 10,
    cols: int = 10,
    palette: str = "ggsci-observable10",
    gap: float = 0.08,
) -> Plan:
    """Draw a waffle chart: a grid of squares where each category fills a share of the squares
    in proportion to its value (parts of a whole).

    values is required: one non-negative number per category, with a positive sum. labels, if
    given, has one name per category (otherwise "cat 1", "cat 2", ...); the legend shows each
    name followed by "(count%)", where count is the number of squares that category fills, so
    the % equals the real share only when rows x cols is 100. rows and cols set the grid size (1-50 each); the whole grid
    represents the sum. palette is a huitu palette. gap is the gap between squares as a
    fraction of a square (0-0.5). Returns a PNG image.
    """
    import huitu

    v = column("values", values)
    if np.any(v < 0):
        raise ValueError("values must not contain negative numbers")
    if float(v.sum()) <= 0:
        raise ValueError("values must sum to a positive number")
    if v.size > MAX_SERIES:
        raise ValueError(f"values has {v.size} entries; the limit is {MAX_SERIES}")
    names = core.labels("labels", labels, v.size)
    r = _int_in("rows", rows, 1, 50)
    c = _int_in("cols", cols, 1, 50)
    pal = core.palette(palette)
    g = _in_range("gap", gap, 0.0, 0.5)

    def plot(ax, journal):
        fig, _ = huitu.plot_waffle(
            v, names, ax=ax, journal=journal, rows=r, cols=c, palette=pal, gap=g,
        )
        return fig

    return Plan(plot, f"Waffle chart, {v.size} categories.")


def streamgraph(
    x: list[float],
    series: list[NamedValues],
    palette: str = "met-monet",
    baseline: Literal["zero", "sym", "wiggle"] = "wiggle",
    alpha: float = 0.9,
    xlabel: str = "",
    ylabel: str = "",
) -> Plan:
    """Draw a streamgraph: stacked areas over x whose baseline is shifted so the flow looks
    balanced; the thickness of a band is the value of that series.

    x is required (usually time, in increasing order). series is required: named series, each
    with exactly as many values as x. palette is a huitu palette. baseline is "zero"
    (plain stacked area), "sym" (mirrored around 0) or "wiggle" (minimizes the slope of the
    layers). alpha is band opacity 0-1. xlabel and ylabel are axis labels (the y ticks are
    hidden by design). Returns a PNG image.
    """
    import huitu

    xs = column("x", x)
    layers = _named("series", series, length=xs.size)
    pal = core.palette(palette)
    a = _in_range("alpha", alpha, 0.0, 1.0)
    xl = optional_text("xlabel", xlabel)
    yl = optional_text("ylabel", ylabel)

    def plot(ax, journal):
        fig, _ = huitu.plot_streamgraph(
            xs, dict(layers), ax=ax, journal=journal, palette=pal, baseline=baseline, alpha=a,
            xlabel=xl, ylabel=yl,
        )
        return fig

    return Plan(plot, f"Streamgraph, {len(layers)} series.")


def connected_scatter(
    x: list[float],
    y: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    palette: str = "met-hiroshige",
    arrow_scale: float = 1.0,
    annotate_first_last: bool = True,
    xlabel: str = "",
    ylabel: str = "",
) -> Plan:
    """Draw a connected scatter plot: points joined in order to show a trajectory through
    (x, y) space over time, with growing markers and a direction arrow mid-way.

    x and y are required, in time order, and must have the same length. Add more trajectories
    in more_series (each with its own y, and its own x or none to share x); when there are
    several trajectories they must all have the same number of points. label names the first
    trajectory and each more_series entry has its own label (labels enable a legend).
    palette is a huitu palette. arrow_scale scales the direction arrow. annotate_first_last
    writes "start" and "end" at the ends of each trajectory. xlabel and ylabel are axis labels.
    Returns a PNG image.
    """
    import huitu

    xs = column("x", x)
    ys = column("y", y)
    arrays, names = series_list(xs, ys, [Series.model_validate(s) for s in more_series], label, "x", "y")
    if len({a.shape[0] for a in arrays}) > 1:
        raise ValueError("all trajectories must have the same number of points")
    if len(arrays) == 1:
        px, py = arrays[0][:, 0], arrays[0][:, 1]
    else:
        # huitu は長さのそろった 2 次元の配列を「複数の軌跡」として読む
        px = np.stack([a[:, 0] for a in arrays])
        py = np.stack([a[:, 1] for a in arrays])
    pal = core.palette(palette)
    sc = core.bounded("arrow_scale", arrow_scale, 0, 20)
    xl = optional_text("xlabel", xlabel)
    yl = optional_text("ylabel", ylabel)
    leg = legend_labels(names)

    def plot(ax, journal):
        fig, _ = huitu.plot_connected_scatter(
            px, py, labels=leg, ax=ax, journal=journal, palette=pal, arrow_scale=sc,
            annotate_first_last=annotate_first_last, xlabel=xl, ylabel=yl,
        )
        return fig

    return Plan(plot, f"Connected scatter, {len(arrays)} trajectory(ies).")


# ---------- operando ----------


def operando_waterfall(
    data: list[list[float]],
    x: list[float] = [],  # noqa: B006
    y: list[float] = [],  # noqa: B006
    cmap: str = "met-hiroshige",
    stagger: float = 0.08,
    auto_stagger: bool = False,
    offset: float = 0.0,
    linewidth: float = 0.9,
    fill: bool = False,
    fill_alpha: float = 0.25,
    xlabel: str = "",
    ylabel: str = "",
    cbar_label: str = "",
    every: int = 1,
    figsize: list[float] = [6.5, 4.5],  # noqa: B006
) -> Plan:
    """Draw operando spectra as a waterfall: each spectrum is one curve, stacked with a vertical
    stagger and colored along the perturbation axis (time, potential, temperature), with a
    colorbar.

    data is required: a table with one row per spectrum (one per perturbation value) and one
    column per spectral point; all rows must have the same length. x, if given, has one value
    per column of data (for example 2-theta); y, if given, has one value per row of data (the
    perturbation); empty means 0, 1, 2, ... cmap is a huitu palette name. stagger is the
    vertical shift between spectra: in the units of the data, or, when auto_stagger is true, a
    fraction of the highest value in data. offset, if not 0, is an explicit shift per spectrum
    in data units and overrides stagger. linewidth is the line width in points. fill shades
    under each curve with opacity fill_alpha (0-1). xlabel and ylabel are axis labels;
    cbar_label labels the colorbar (default: ylabel, else "perturbation"). every draws every
    k-th spectrum only. figsize is [width, height] in inches, used when the plot is not a
    panel. Returns a PNG image.
    """
    import huitu

    z, xs, ys = _heat(data, x, y)
    cm = core.palette(cmap)
    st = core.bounded("stagger", stagger, 0, 1e9)
    off = core.bounded("offset", offset, 0, 1e9) or None
    lw = core.bounded("linewidth", linewidth, 0, 20)
    fa = _in_range("fill_alpha", fill_alpha, 0.0, 1.0)
    ev = _int_in("every", every, 1, MAX_POINTS)
    fs = _figsize(figsize)
    xl, yl, cl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel), optional_text("cbar_label", cbar_label)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_waterfall(
            z, xs, ys, ax=ax, journal=journal, cmap=cm, stagger=st, auto_stagger=auto_stagger,
            offset=off, linewidth=lw, fill=fill, fill_alpha=fa, xlabel=xl, ylabel=yl,
            cbar_label=cl, every=ev, figsize=fs,
        )
        return fig

    return Plan(plot, f"Operando waterfall, {z.shape[0]} spectra x {z.shape[1]} points.")


def operando_echem(
    data: list[list[float]],
    x: list[float],
    y: list[float],
    echem: list[float],
    cmap: str = "crameri-batlow",
    xlabel: str = "",
    ylabel: str = "time / capacity",
    echem_xlabel: str = "E (V)",
    cbar_label: str = "",
    width_ratios: list[float] = [2.5, 1.0],  # noqa: B006
    echem_color: str = "#BC3C29",
    contour_levels: list[float] = [],  # noqa: B006
    log_z: bool = False,
) -> Plan:
    """Draw the classic operando battery figure: a spectral heatmap (XRD, Raman) on the left and
    the electrochemical profile (voltage against the same time or capacity axis) on the right,
    sharing the vertical axis. It makes its own two-panel figure, so it cannot be a panel of
    multi_panel_figure.

    data, x, y and echem are required. data is a table with one row per spectrum and one column
    per spectral point (all rows the same length). x has one value per column of data (for
    example 2-theta). y has one value per row of data (time or capacity). echem has one value
    per row of data (for example voltage). cmap is a huitu palette name. xlabel labels the
    heatmap x axis; ylabel the shared y axis; echem_xlabel the profile x axis; cbar_label the
    colorbar (default "Intensity"). width_ratios is the relative width [heatmap, profile], both
    positive. echem_color is a single color for the profile line. contour_levels, if given,
    draws white contour lines at those intensity values (increasing). log_z uses a log color
    scale (needs positive intensities). Returns a PNG image.
    """
    import huitu

    z, xs, ys = _heat(data, x, y)
    if xs is None or ys is None:
        raise ValueError("x and y are required")
    e = column("echem", echem)
    if e.size != z.shape[0]:
        raise ValueError(f"echem must have {z.shape[0]} values (one per row of data) but has {e.size}")
    # 大きい順の y でも行と目盛りが食い違わないよう並べ替え、電気化学の列も同じ順にする
    z, xs, ys, rows, _ = core.ascending_grid(z, xs, ys)
    e = e[rows]
    cm = core.palette(cmap)
    xl = optional_text("xlabel", xlabel)
    yl = text("ylabel", ylabel)
    exl = text("echem_xlabel", echem_xlabel)
    cl = optional_text("cbar_label", cbar_label)
    if len(width_ratios) != 2:
        raise ValueError("width_ratios must be two numbers: [heatmap, profile]")
    wr = tuple(core.bounded("width_ratios", v, 0.01, 100) for v in width_ratios)
    ec = _color("echem_color", echem_color)
    levels = None
    if contour_levels:
        if len(contour_levels) > MAX_CONTOUR_LEVELS:
            raise ValueError(
                f"contour_levels has {len(contour_levels)} entries; the limit is {MAX_CONTOUR_LEVELS}"
            )
        levels = column("contour_levels", contour_levels).tolist()
        if any(b <= a for a, b in zip(levels, levels[1:])):
            raise ValueError("contour_levels must be increasing")
    if log_z and not np.any(z > 0):
        raise ValueError("log_z needs at least one positive value in data")

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_xrd_echem(
            z, xs, ys, echem=e, journal=journal, cmap=cm, xlabel=xl, ylabel=yl, echem_xlabel=exl,
            cbar_label=cl, width_ratios=wr, echem_color=ec, contour_levels=levels, log_z=log_z,
        )
        return fig

    return Plan(plot, f"Operando heatmap with electrochemistry, {z.shape[0]} spectra.")


def operando_surface(
    data: list[list[float]],
    x: list[float] = [],  # noqa: B006
    y: list[float] = [],  # noqa: B006
    cmap: str = "crameri-batlow",
    elev: float = 30.0,
    azim: float = -60.0,
    xlabel: str = "",
    ylabel: str = "",
    zlabel: str = "",
    stride: int = 1,
) -> Plan:
    """Draw operando spectra as a 3-D surface over (spectral axis, perturbation axis, intensity).
    It makes its own 3-D axes, so it cannot be a panel of multi_panel_figure.

    data is required: a table with one row per spectrum and one column per spectral point; all
    rows must have the same length. x, if given, has one value per column of data; y, if given,
    one value per row of data; empty means 0, 1, 2, ... cmap is a huitu palette name. elev and
    azim are the view angles in degrees. xlabel, ylabel and zlabel are axis labels (defaults
    "2theta (deg)", "time", "Intensity"). stride draws every k-th column of the surface (raise
    it for wide tables). Returns a PNG image.
    """
    import huitu

    z, xs, ys = _heat(data, x, y)
    cm = core.palette(cmap)
    el = _in_range("elev", elev, -90.0, 90.0)
    az = _in_range("azim", azim, -360.0, 360.0)
    st = _int_in("stride", stride, 1, MAX_POINTS)
    xl, yl, zl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel), optional_text("zlabel", zlabel)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_3d_surface(
            z, xs, ys, journal=journal, cmap=cm, elev=el, azim=az, xlabel=xl, ylabel=yl,
            zlabel=zl, stride=st,
        )
        return fig

    return Plan(plot, f"Operando 3-D surface, {z.shape[0]} spectra x {z.shape[1]} points.")


def operando_diffmap(
    data: list[list[float]],
    x: list[float] = [],  # noqa: B006
    y: list[float] = [],  # noqa: B006
    reference_index: int = 0,
    reference_spectrum: list[float] = [],  # noqa: B006
    cmap: str = "ft-diverging",
    xlabel: str = "",
    ylabel: str = "",
    cbar_label: str = "$\\Delta$ Intensity",
    symmetric: bool = True,
) -> Plan:
    """Draw a difference heatmap of operando spectra: each row is the spectrum minus a reference
    spectrum, so only what changed stands out.

    data is required: a table with one row per spectrum and one column per spectral point; all
    rows must have the same length. x, if given, has one value per column of data; y, if given,
    one value per row of data; empty means 0, 1, 2, ... The reference is row reference_index of
    data (0 = the first spectrum), unless reference_spectrum is given: then it is that spectrum,
    with one value per column of data. cmap is a huitu palette name. xlabel and ylabel are axis
    labels, cbar_label the colorbar label. symmetric centers the color scale on 0. Returns a PNG
    image.
    """
    import huitu

    z, xs, ys = _heat(data, x, y)
    if reference_spectrum:
        ref = column("reference_spectrum", reference_spectrum)
        if ref.size != z.shape[1]:
            raise ValueError(f"reference_spectrum must have {z.shape[1]} values but has {ref.size}")
        reference = ref
    else:
        reference = _int_in("reference_index", reference_index, 0, z.shape[0] - 1)
    # 大きい順の x・y でも行・列と目盛りが食い違わないよう並べ替え、参照もそれに合わせる
    z, xs, ys, rows, cols = core.ascending_grid(z, xs, ys)
    if reference_spectrum:
        reference = reference[cols]
    else:
        reference = int(np.flatnonzero(rows == reference)[0])
    cm = core.palette(cmap)
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)
    cl = text("cbar_label", cbar_label)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_diffmap(
            z, xs, ys, reference=reference, ax=ax, journal=journal, cmap=cm, xlabel=xl,
            ylabel=yl, cbar_label=cl, symmetric=symmetric,
        )
        return fig

    return Plan(plot, f"Operando difference map, {z.shape[0]} spectra.")


def operando_peak_evolution(
    y: list[float],
    series: list[NamedValues],
    palette: str = "ggsci-npg",
    markers: bool = True,
    marker_size: float = 20.0,
    linewidth: float = 1.4,
    xlabel: str = "",
    ylabel: str = "",
    legend_loc: Literal[
        "best", "upper right", "upper left", "lower left", "lower right", "right",
        "center left", "center right", "lower center", "upper center", "center",
    ] = "best",
) -> Plan:
    """Draw how fit parameters (peak position, width, area) evolve along the perturbation axis
    (time, potential, temperature): one curve per named series against y.

    y is required: the perturbation values, drawn on the horizontal axis. series is required:
    named series, each with exactly as many values as y. palette is a huitu palette.
    markers draws a dot at each point, of area marker_size (points squared). linewidth is the
    line width in points. xlabel and ylabel are axis labels. legend_loc places the legend.
    Returns a PNG image.
    """
    import huitu

    ys = column("y", y)
    curves = _named("series", series, length=ys.size)
    pal = core.palette(palette)
    ms = core.bounded("marker_size", marker_size, 0, 2000)
    lw = core.bounded("linewidth", linewidth, 0, 20)
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_peak_evolution(
            ys, dict(curves), ax=ax, journal=journal, palette=pal, markers=markers,
            marker_size=ms, linewidth=lw, xlabel=xl, ylabel=yl, legend_loc=legend_loc,
        )
        return fig

    return Plan(plot, f"Operando peak evolution, {len(curves)} series.")


def operando_contour(
    data: list[list[float]],
    x: list[float] = [],  # noqa: B006
    y: list[float] = [],  # noqa: B006
    cmap: str = "met-hiroshige",
    levels: int = 14,
    filled: bool = True,
    reference_peaks: list[float] = [],  # noqa: B006
    xlabel: str = "",
    ylabel: str = "",
    cbar_label: str = "Intensity",
) -> Plan:
    """Draw operando spectra as a contour map (filled or line contours of intensity over the
    spectral axis and the perturbation axis), with an optional colorbar and reference lines.

    data is required: a table with one row per spectrum and one column per spectral point; all
    rows must have the same length. x, if given, has one value per column of data; y, if given,
    one value per row of data; empty means 0, 1, 2, ... cmap is a huitu palette name. levels is
    the number of contour levels (2-200). filled fills between contours, otherwise only lines
    are drawn. reference_peaks are x positions drawn as thin white dashed vertical lines (for
    example expected Bragg peaks). xlabel and ylabel are axis labels, cbar_label the colorbar
    label. Returns a PNG image.
    """
    import huitu

    z, xs, ys = _heat(data, x, y)
    cm = core.palette(cmap)
    lv = _int_in("levels", levels, 2, 200)
    peaks = column("reference_peaks", reference_peaks).tolist() if reference_peaks else None
    xl, yl = optional_text("xlabel", xlabel), optional_text("ylabel", ylabel)
    cl = text("cbar_label", cbar_label)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando_contour(
            z, xs, ys, ax=ax, journal=journal, cmap=cm, levels=lv, filled=filled,
            reference_peaks=peaks, xlabel=xl, ylabel=yl, cbar_label=cl,
        )
        return fig

    return Plan(plot, f"Operando contour map, {z.shape[0]} spectra.")


KINDS = [
    Kind("ridgeline_plot", "Ridgeline plot", "plot_ridgeline", ridgeline),
    Kind("dumbbell_plot", "Dumbbell chart", "plot_dumbbell", dumbbell),
    Kind("slope_plot", "Slope chart", "plot_slope", slope),
    Kind("bump_plot", "Bump chart", "plot_bump", bump),
    Kind("parallel_coordinates_plot", "Parallel coordinates", "plot_parallel", parallel_coordinates),
    Kind("waffle_plot", "Waffle chart", "plot_waffle", waffle),
    Kind("streamgraph_plot", "Streamgraph", "plot_streamgraph", streamgraph),
    Kind("connected_scatter_plot", "Connected scatter", "plot_connected_scatter", connected_scatter),
    Kind("operando_waterfall_plot", "Operando waterfall", "plot_operando_waterfall", operando_waterfall),
    Kind("operando_echem_plot", "Operando heatmap with electrochemistry", "plot_operando_xrd_echem", operando_echem, panel=False),
    Kind("operando_surface_plot", "Operando 3-D surface", "plot_operando_3d_surface", operando_surface, panel=False),
    Kind("operando_diffmap_plot", "Operando difference map", "plot_operando_diffmap", operando_diffmap),
    Kind("operando_peak_evolution_plot", "Operando peak evolution", "plot_operando_peak_evolution", operando_peak_evolution),
    Kind("operando_contour_plot", "Operando contour map", "plot_operando_contour", operando_contour),
]
