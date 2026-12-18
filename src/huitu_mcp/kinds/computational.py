"""計算科学の図（バンド・DOS・COHP・Pourbaix・状態図・結晶構造）。huitu.computational を包む。"""

from __future__ import annotations

import importlib.util
import re
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.colors import is_color_like
from pydantic import BaseModel, ConfigDict, Field

from huitu_mcp.core import (
    MAX_CELLS,
    MAX_LABEL,
    MAX_POINTS,
    MAX_SERIES,
    Kind,
    Plan,
    axis_range,
    bounded,
    column,
    matrix,
    number,
    optional_column,
    optional_text,
    same_length,
    text,
)

# CIF の本文の大きさの上限（バイト）
MAX_CIF_BYTES = 200_000
# CIF の _atom_site のループに並べられるデータ行の数の上限（概算）
MAX_CIF_SITE_ROWS = 500
# 対称操作を展開したあとの原子数の上限
MAX_ATOMS = 2_000


def _color(name: str, value: str) -> str:
    """matplotlib が色として読める文字列だけを受ける。"""
    if not isinstance(value, str) or not is_color_like(value):
        raise ValueError(f"{name} is not a color matplotlib understands: {value!r}")
    return value


def _unit_interval(name: str, value: float) -> float:
    v = number(name, value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return v


# ---------- バンド構造 ----------


class KPoint(BaseModel):
    """A high-symmetry k-point: a label and its position along the k-path."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(description='Label such as "G", "X" or "M".')
    position: float = Field(description="Position along the k-path (same units as kpath).")


def band(
    kpath: list[float],
    bands: list[list[float]],
    k_labels: list[str] = [],  # noqa: B006
    k_ticks: list[float] = [],  # noqa: B006
    kpoints: list[KPoint] = [],  # noqa: B006
    y_range: list[float] = [],  # noqa: B006
    color: str = "#262626",
    linewidth: float = 0.6,
) -> Plan:
    """Draw an electronic band structure: energy (eV, relative to the Fermi level) against the
    k-path, one line per band, with a dashed line at E = 0.

    kpath is the k-path coordinate (one value per k-point). bands is a list of bands: each entry
    is one band's energies and must have as many values as kpath. Energies must already be shifted
    so the Fermi level is 0. High-symmetry points can be marked two ways. k_labels and k_ticks are
    paired (same length): labels and their positions, drawn with faint vertical lines. kpoints is
    a list of label and position pairs drawn with solid vertical lines; it is used only when
    k_labels and k_ticks are not both given. y_range is [min, max] in eV. color is any matplotlib
    color and linewidth the line width. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    k = column("kpath", kpath)
    if len(bands) > MAX_POINTS:
        raise ValueError(f"bands has {len(bands)} entries; the limit is {MAX_POINTS}")
    if k.size * len(bands) > MAX_CELLS:
        raise ValueError(f"bands has more than {MAX_CELLS} values")
    cols = [column(f"bands[{i}]", b) for i, b in enumerate(bands)]
    if not cols:
        raise ValueError("bands is empty")
    for i, c in enumerate(cols):
        if c.size != k.size:
            raise ValueError(f"bands[{i}] has {c.size} values but kpath has {k.size}")
    table = np.column_stack([k] + cols)

    labels_ = [text("k_labels", t) for t in k_labels]
    ticks = column("k_ticks", k_ticks).tolist() if k_ticks else []
    if bool(labels_) != bool(ticks):
        raise ValueError("k_labels and k_ticks must be given together")
    if len(labels_) != len(ticks):
        raise ValueError("k_labels and k_ticks must have the same length")
    if len(kpoints) > MAX_SERIES * 4:
        raise ValueError("kpoints has too many entries")
    kp = []
    for p in kpoints:
        p = KPoint.model_validate(p)  # Python から辞書で呼ばれたとき
        kp.append((text("kpoints.label", p.label), number("kpoints.position", p.position)))
    y_lim = axis_range("y_range", y_range)
    line_color = _color("color", color)
    lw = bounded("linewidth", linewidth, 0, 20)
    if lw <= 0:
        raise ValueError("linewidth must be positive")

    def plot(ax, journal):
        fig, _ = huitu.plot_band(
            table,
            ax=ax,
            journal=journal,
            kpoints=kp or None,
            k_labels=labels_ or None,
            k_ticks=ticks or None,
            ylim=y_lim,
            color=line_color,
            linewidth=lw,
        )
        return fig

    return Plan(plot, f"Band structure, {len(cols)} bands, {k.size} k-points.")


# ---------- DOS / COHP ----------


class Projection(BaseModel):
    """One projected curve (for example a per-orbital DOS or a per-bond COHP)."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(description='Legend label, for example "Fe-d". Must be unique and not "total".')
    values: list[float] = Field(description="Values at each energy; same length as the energy column.")


def _projections(energy: np.ndarray, items: list[Projection]) -> dict[str, np.ndarray]:
    if len(items) > MAX_SERIES:
        raise ValueError(f"projections has {len(items)} entries; the limit is {MAX_SERIES}")
    out: dict[str, np.ndarray] = {}
    for i, p in enumerate(items):
        p = Projection.model_validate(p)  # Python から辞書で呼ばれたとき
        name = text(f"projections[{i}].label", p.label)
        if not name:
            raise ValueError(f"projections[{i}].label is empty")
        if name.lower() == "total":
            raise ValueError(f'projections[{i}].label must not be "total" (huitu skips it)')
        if name in out:
            raise ValueError(f"projections has the label {name!r} twice")
        v = column(f"projections[{i}].values", p.values)
        if v.size != energy.size:
            raise ValueError(f"projections[{i}] has {v.size} values but energy has {energy.size}")
        out[name] = v
    return out


def dos(
    energy: list[float],
    total: list[float],
    projections: list[Projection] = [],  # noqa: B006
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    fill_total: bool = True,
) -> Plan:
    """Draw a density of states: total DOS with optional projected curves, with a dashed line at
    the Fermi level (E = 0).

    energy (eV, relative to the Fermi level) and total (states/eV) are required and must have the
    same length. Each entry of projections is one extra curve with a unique label and values of
    the same length. orientation "horizontal" (default) puts energy on x and DOS on y; "vertical"
    puts DOS on x and energy on y, which suits placing it beside a band structure. fill_total
    shades the area under the total DOS. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    e = column("energy", energy)
    t = column("total", total)
    same_length(energy=e, total=t)
    proj = _projections(e, projections)

    def plot(ax, journal):
        fig, _ = huitu.plot_dos(
            np.column_stack([e, t]),
            ax=ax,
            journal=journal,
            projections=dict(proj),
            orientation=orientation,
            fill_total=fill_total,
        )
        return fig

    return Plan(plot, f"DOS plot, {e.size} points, {len(proj)} projection(s).")


def cohp(
    energy: list[float],
    cohp: list[float],
    icohp: list[float] = [],  # noqa: B006
    projections: list[Projection] = [],  # noqa: B006
    show_icohp: bool = False,
    bonding_color: str = "tab:blue",
    antibonding_color: str = "tab:red",
    line_color: str = "black",
) -> Plan:
    """Draw a COHP curve: energy (eV, relative to the Fermi level) on y, COHP on x. Raw COHP
    convention: bonding states are negative (left, shaded in bonding_color) and antibonding states
    positive (right, shaded in antibonding_color).

    energy and cohp are required and must have the same length. icohp (integrated COHP), if
    given, must have that length too; with show_icohp set to true it is drawn on a second x axis
    at the top, and show_icohp then requires icohp. Each entry of projections is one extra curve
    (for example one bond) with a unique label and values of the same length. The three color
    arguments take any matplotlib color. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    e = column("energy", energy)
    c = column("cohp", cohp)
    ic = optional_column("icohp", icohp)
    same_length(energy=e, cohp=c, icohp=ic)
    if show_icohp and ic is None:
        raise ValueError("show_icohp needs the icohp column")
    proj = _projections(e, projections)
    colors = {
        "bonding_color": _color("bonding_color", bonding_color),
        "antibonding_color": _color("antibonding_color", antibonding_color),
        "color": _color("line_color", line_color),
    }
    table = np.column_stack([e, c] + ([ic] if ic is not None else []))

    def plot(ax, journal):
        fig, _ = huitu.plot_cohp(
            table,
            ax=ax,
            journal=journal,
            projections=dict(proj),
            show_icohp=show_icohp,
            **colors,
        )
        return fig

    return Plan(plot, f"COHP plot, {e.size} points, {len(proj)} projection(s).")


# ---------- Pourbaix・状態図 ----------


class Region(BaseModel):
    """A labelled polygon region (a stability field or a phase field)."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(description='Text drawn in the region, for example "Fe2O3" or "alpha + liquid".')
    x: list[float] = Field(
        description="x values of the polygon vertices (pH for a Pourbaix diagram, composition for a phase diagram)."
    )
    y: list[float] = Field(
        description="y values of the polygon vertices (E in V for a Pourbaix diagram, temperature for a phase diagram); same length as x."
    )
    color: str = Field(default="", description="Fill color (any matplotlib color). Leave empty for the default cycle.")


def _regions(items: list[Region]) -> list[dict]:
    if not items:
        raise ValueError("regions is empty")
    if len(items) > MAX_SERIES:
        raise ValueError(f"regions has {len(items)} entries; the limit is {MAX_SERIES}")
    out = []
    for i, r in enumerate(items):
        r = Region.model_validate(r)  # Python から辞書で呼ばれたとき
        x = column(f"regions[{i}].x", r.x)
        y = column(f"regions[{i}].y", r.y)
        if x.size != y.size:
            raise ValueError(f"regions[{i}] x and y differ in length")
        if x.size < 3:
            raise ValueError(f"regions[{i}] needs at least 3 vertices")
        color = _color(f"regions[{i}].color", r.color) if r.color else None
        out.append(
            {
                "label": text(f"regions[{i}].label", r.label),
                "vertices": np.column_stack([x, y]),
                "color": color,
            }
        )
    return out


def pourbaix(
    regions: list[Region],
    ph_range: list[float] = [],  # noqa: B006
    e_range: list[float] = [],  # noqa: B006
    water_stability: bool = True,
    alpha: float = 0.45,
    edge_color: str = "black",
) -> Plan:
    """Draw a Pourbaix (E-pH) diagram from labelled stability regions, with optional dashed lines
    for the water stability window (H2/H2O and O2/H2O at 25 degC).

    Each entry of regions is one polygon: a label, the x values (pH) and y values (E in V vs SHE)
    of its vertices (at least 3, same length; the polygon closes itself), and an optional color.
    Species labels such as "Fe2O3" or "Fe3+" are drawn with subscripts and charges. ph_range is
    [min, max] (default [0, 14]) and e_range is [min, max] in V (default [-1, 2]).
    water_stability toggles the dashed lines. alpha is the fill opacity (0 to 1) and edge_color
    the polygon outline color. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    data = _regions(regions)
    ph = axis_range("ph_range", ph_range) or (0.0, 14.0)
    e = axis_range("e_range", e_range) or (-1.0, 2.0)
    a = _unit_interval("alpha", alpha)
    edge = _color("edge_color", edge_color)

    def plot(ax, journal):
        fig, _ = huitu.plot_pourbaix(
            data,
            ax=ax,
            journal=journal,
            ph_range=ph,
            e_range=e,
            water_stability=water_stability,
            alpha=a,
            edgecolor=edge,
        )
        return fig

    return Plan(plot, f"Pourbaix diagram, {len(data)} region(s).")


class Invariant(BaseModel):
    """A marked point on a phase diagram, for example a eutectic or peritectic."""

    model_config = ConfigDict(extra="forbid")

    x: float = Field(description="Composition of the point.")
    y: float = Field(description="Temperature of the point.")
    label: str = Field(description='Text next to the point, for example "eutectic".')


def phase_diagram(
    regions: list[Region],
    xlabel: str = "",
    ylabel: str = "",
    invariants: list[Invariant] = [],  # noqa: B006
    alpha: float = 0.4,
    edge_color: str = "black",
) -> Plan:
    """Draw a binary phase diagram from labelled phase fields, with optional marked points.

    Each entry of regions is one polygon: a label, the x values (composition) and y values
    (temperature) of its vertices (at least 3, same length; the polygon closes itself), and an
    optional color. invariants lists marked points (eutectic, peritectic, ...), each with x, y
    and a label. xlabel and ylabel replace the default axis names ("Composition" and
    "Temperature (degC)"). alpha is the fill opacity (0 to 1) and edge_color the polygon outline
    color. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    data = _regions(regions)
    if len(invariants) > MAX_SERIES * 4:
        raise ValueError("invariants has too many entries")
    marks = []
    for p in (Invariant.model_validate(p) for p in invariants):  # Python から辞書で呼ばれたとき
        marks.append(
            (number("invariants.x", p.x), number("invariants.y", p.y), text("invariants.label", p.label))
        )
    a = _unit_interval("alpha", alpha)
    edge = _color("edge_color", edge_color)
    x_name = optional_text("xlabel", xlabel)
    y_name = optional_text("ylabel", ylabel)
    # 軸名は指定があるときだけ渡す（huitu の既定の軸名を使う）
    extra = {}
    if x_name:
        extra["xlabel"] = x_name
    if y_name:
        extra["ylabel"] = y_name

    def plot(ax, journal):
        fig, _ = huitu.plot_phase_diagram(
            data,
            ax=ax,
            journal=journal,
            invariants=marks or None,
            alpha=a,
            edgecolor=edge,
            **extra,
        )
        return fig

    return Plan(plot, f"Phase diagram, {len(data)} region(s), {len(marks)} marked point(s).")


# ---------- 結晶構造 ----------

_ROTATION = re.compile(r"^\s*-?\d+(\.\d+)?[xyz](\s*,\s*-?\d+(\.\d+)?[xyz])*\s*$")


def _require_ase() -> None:
    """ASE が無いときは、入れ方を添えて断る。"""
    if importlib.util.find_spec("ase") is None:
        raise ValueError(
            "crystal_structure_plot needs the ASE library, which is not installed in this "
            "environment. Install huitu with its 'crystal' extra (pip install 'huitu[crystal]')."
        )


def _site_rows(cif: str) -> int:
    """_atom_site のループにあるデータ行の数の概算。読む前に、行数の多すぎる CIF を断るために使う。"""
    lines = cif.splitlines()
    best = 0
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() == "loop_":
            j = i + 1
            tags = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip().lower())
                j += 1
            rows = 0
            while j < len(lines):
                t = lines[j].strip()
                if t.lower() == "loop_" or t.startswith(("_", "data_")):
                    break
                if t and not t.startswith("#"):
                    rows += 1
                j += 1
            if any(t.startswith("_atom_site") for t in tags):
                best = max(best, rows)
            i = j
        else:
            i += 1
    return best


def _check_atom_count(path: Path) -> None:
    """ASE で読み、対称操作を展開したあとの原子数が多すぎるものは、描く前に断る。"""
    import ase.io

    try:
        atoms = ase.io.read(path)
    except Exception as e:  # ASE の読み込み失敗は、利用者に分かる言葉にする
        raise ValueError(f"could not read the CIF text: {e}") from e
    if len(atoms) > MAX_ATOMS:
        raise ValueError(f"the structure has {len(atoms)} atoms after symmetry expansion; the limit is {MAX_ATOMS}")


def crystal(
    cif: str,
    radii: float = 0.5,
    rotation: str = "0x,0y,0z",
    scale: float = 1.0,
    figsize: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw a crystal structure in three orthogonal views (xy, xz, yz) with the ASE library, with
    an atom legend, a 2 angstrom scale bar and the unit-cell box. Needs ASE (huitu's "crystal"
    extra); the tool says so if it is missing.

    cif is the text of a CIF file (not a path), at most 200 KB. radii scales the atom radii
    (default 0.5). rotation is the view rotation of the first panel as ASE angle text, for example
    "0x,0y,0z" or "10x,20y". scale is the drawing scale in pixels per angstrom (default 1.0).
    figsize is [width, height] in inches (default [6, 2.2]). journal picks a style preset.
    This plot builds its own three-panel layout, so it cannot be a panel of multi_panel_figure.
    Returns a PNG image.
    """
    import huitu

    _require_ase()
    if not cif.strip():
        raise ValueError("cif is empty")
    if len(cif.encode("utf-8")) > MAX_CIF_BYTES:
        raise ValueError(f"cif is larger than {MAX_CIF_BYTES} bytes")
    if "data_" not in cif:
        raise ValueError("cif does not look like CIF text (no data_ block)")
    rows = _site_rows(cif)
    if rows > MAX_CIF_SITE_ROWS:
        raise ValueError(f"cif lists about {rows} atom sites; the limit is {MAX_CIF_SITE_ROWS}")
    r = bounded("radii", radii, 0, 5)
    if r <= 0:
        raise ValueError("radii must be positive")
    if not _ROTATION.match(rotation) or len(rotation) > MAX_LABEL:
        raise ValueError('rotation must look like "10x,20y,30z"')
    s = bounded("scale", scale, 0, 20)
    if s <= 0:
        raise ValueError("scale must be positive")
    size = None
    if figsize:
        if len(figsize) != 2:
            raise ValueError("figsize must be two numbers: [width, height]")
        w, h = (number("figsize", v) for v in figsize)
        if not (0 < w <= 20 and 0 < h <= 20):
            raise ValueError("figsize values must be between 0 and 20 inches")
        size = (w, h)

    def plot(ax, journal):
        # CIF は一時ディレクトリに書き、描き終えたら消える（利用者のファイルには書かない）
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "structure.cif"
            path.write_text(cif, encoding="utf-8")
            _check_atom_count(path)
            extra = {"figsize": size} if size else {}
            try:
                fig, _ = huitu.plot_crystal_ase(
                    path, journal=journal, radii=r, rotation=rotation, scale=s, **extra
                )
            except ImportError:
                raise
            except Exception as e:  # ASE の読み込み失敗は、利用者に分かる言葉にする
                raise ValueError(f"could not draw the structure from the CIF text: {e}") from e
        return fig

    return Plan(plot, "Crystal structure, three views.")


KINDS = [
    Kind("band_structure_plot", "Band structure", "plot_band", band),
    Kind("dos_plot", "Density of states", "plot_dos", dos),
    Kind("cohp_plot", "COHP", "plot_cohp", cohp),
    Kind("pourbaix_plot", "Pourbaix diagram", "plot_pourbaix", pourbaix),
    Kind("phase_diagram_plot", "Phase diagram", "plot_phase_diagram", phase_diagram),
    Kind("crystal_structure_plot", "Crystal structure (ASE)", "plot_crystal_ase", crystal, panel=False),
]
