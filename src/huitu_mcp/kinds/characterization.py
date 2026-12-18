"""測定（キャラクタリゼーション）の図。huitu.characterization を包む。"""

from __future__ import annotations

from typing import Literal

import numpy as np

from huitu_mcp.core import (
    ascending_grid,
    Kind,
    Plan,
    Series,
    MAX_CONTOUR_LEVELS,
    MAX_LABEL,
    axis_range,
    bounded,
    column,
    legend_labels,
    matrix,
    number,
    one_or_many,
    optional_column,
    optional_text,
    palette,
    same_length,
    series_list,
    text,
)

# huitu の place_legend が受ける凡例の置き方（False 相当は "none"）
LegendMode = Literal[
    "auto", "inline", "best", "upper right", "upper left", "lower right", "lower left", "outside", "none"
]


def rietveld(
    two_theta: list[float],
    observed: list[float],
    calculated: list[float],
    background: list[float] = [],  # noqa: B006 — 空の一覧を既定にすると、ホストの入力欄が「1 行 1 値」になる
    bragg_positions: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw a Rietveld refinement figure: observed points, calculated line, optional background,
    optional Bragg tick marks, and the difference curve in a lower panel.

    two_theta, observed and calculated are required and must have the same length.
    background, if given, must have that length too. bragg_positions are 2-theta values.
    Values must be finite. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    tt = column("two_theta", two_theta)
    obs = column("observed", observed)
    calc = column("calculated", calculated)
    same_length(two_theta=tt, observed=obs, calculated=calc)
    cols = [tt, obs, calc]
    if background:
        bkg = column("background", background)
        same_length(two_theta=tt, background=bkg)
        cols.append(bkg)
    hkl = column("bragg_positions", bragg_positions).tolist() if bragg_positions else None

    def plot(ax, journal):
        # huitu には配列だけを渡す（文字列やパスを渡すと、huitu はファイルを読みに行く）
        fig, _ = huitu.plot_rietveld(
            np.column_stack(cols),
            journal=journal,
            hkl_positions=hkl,
            bragg_label="Bragg" if hkl else "",
        )
        return fig

    return Plan(plot, f"Rietveld plot, {tt.size} points.")


def xrd(
    two_theta: list[float],
    intensity: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    hkl_positions: list[float] = [],  # noqa: B006
    hkl_labels: list[str] = [],  # noqa: B006
    normalize: bool = True,
    offset: float = 1.05,
    legend: LegendMode = "auto",
    hkl_stagger: bool = True,
    x_range: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw an XRD pattern (intensity against 2-theta). Add more patterns in more_series to stack
    them with a vertical offset, for example several samples or a reference.

    two_theta and intensity are required and must have the same length. Each entry of more_series
    has its own y, and its own x or none (then it shares two_theta). hkl_positions and hkl_labels
    are paired: a 2-theta value and its text such as "(110)". normalize scales each pattern to 0-1
    before stacking. offset is the vertical step between stacked patterns (0 to 100). legend picks
    the legend placement ("none" hides it). hkl_stagger staggers neighbouring hkl labels at
    different heights so that they do not overlap. x_range is [min, max] in degrees. Returns a
    PNG image.
    """
    import huitu

    tt = column("two_theta", two_theta)
    y = column("intensity", intensity)
    arrays, names = series_list(tt, y, more_series, label, "two_theta", "intensity")
    hkl = None
    if hkl_positions or hkl_labels:
        pos = column("hkl_positions", hkl_positions)
        if len(hkl_labels) != pos.size:
            raise ValueError("hkl_positions and hkl_labels must have the same length")
        hkl = {float(p): text("hkl_labels", t) for p, t in zip(pos, hkl_labels)}
    off = bounded("offset", offset, 0, 1e9)
    xlim = axis_range("x_range", x_range)

    def plot(ax, journal):
        fig, _ = huitu.plot_xrd(
            one_or_many(arrays),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            offset=off,
            hkl=hkl,
            normalize=normalize,
            legend=legend,
            xlim=xlim,
            hkl_stagger=hkl_stagger,
        )
        return fig

    return Plan(plot, f"XRD plot, {len(arrays)} pattern(s).")


def _spectra(x_name, x, y_name, y, label, more_series):
    """主の (x, y) と重ねる系列を、2 列の配列の一覧とラベルにする。"""
    xs = column(x_name, x)
    ys = column(y_name, y)
    return series_list(xs, ys, more_series, label, x_name, y_name)


def xps(
    binding_energy: list[float],
    intensity: list[float],
    label: str = "raw",
    baseline_x: list[float] = [],  # noqa: B006
    baseline_y: list[float] = [],  # noqa: B006
    fits: list[Series] = [],  # noqa: B006
) -> Plan:
    """Draw an XPS spectrum (intensity against binding energy, with the energy axis reversed).
    Optionally overlay a background curve and fitted peak components.

    binding_energy and intensity are required and must have the same length. label names the raw
    curve in the legend (default "raw"). baseline_y is a background such as Shirley, drawn as a
    grey dashed line; baseline_x is its own energy column, or leave it empty to share
    binding_energy (then baseline_y must have the same length). Each entry of fits is one fitted
    component, drawn as a filled curve with a solid line: its y, its own x or none (then it shares
    binding_energy), and a label. Returns a PNG image.
    """
    import huitu

    x = column("binding_energy", binding_energy)
    y = column("intensity", intensity)
    same_length(binding_energy=x, intensity=y)
    lab = text("label", label)
    base = None
    if baseline_x and not baseline_y:
        raise ValueError("baseline_x was given without baseline_y")
    if baseline_y:
        by = column("baseline_y", baseline_y)
        bx = column("baseline_x", baseline_x) if baseline_x else x
        if bx.size != by.size:
            raise ValueError("baseline_x and baseline_y differ in length")
        base = (bx, by)
    if len(fits) > 40:
        raise ValueError("fits has too many entries; the limit is 40")
    comps = []
    for i, f in enumerate(fits):
        fy = column(f"fits[{i}].y", f.y)
        fx = column(f"fits[{i}].x", f.x) if f.x else x
        if fx.size != fy.size:
            raise ValueError(f"fits[{i}] x and y differ in length")
        comps.append((fx, fy, text(f"fits[{i}].label", f.label) or f"component {i + 1}"))

    def plot(ax, journal):
        fig, _ = huitu.plot_xps(
            np.column_stack([x, y]),
            ax=ax,
            journal=journal,
            fits=comps or None,
            baseline=base,
            label=lab,
        )
        return fig

    return Plan(plot, f"XPS spectrum, {len(comps)} fitted component(s).")


def raman(
    raman_shift: list[float],
    intensity: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    normalize: bool = True,
    offset: float = 1.05,
    legend: LegendMode = "auto",
    label_trim: int = 24,
    x_range: list[float] = [],  # noqa: B006
    smart_xlim: bool = True,
) -> Plan:
    """Draw a Raman spectrum (intensity against Raman shift in cm^-1). Add more spectra in
    more_series to stack them with a vertical offset.

    raman_shift and intensity are required and must have the same length. Each entry of
    more_series has its own y, and its own x or none (then it shares raman_shift). normalize
    scales each spectrum to 0-1 before stacking. offset is the vertical step between stacked
    spectra. legend picks the legend placement ("none" hides it). label_trim cuts longer legend
    labels to that many characters; 0 turns trimming off. x_range is [min, max]; when empty and
    smart_xlim is true, the range is trimmed to the data. Returns a PNG image.
    """
    import huitu

    arrays, names = _spectra("raman_shift", raman_shift, "intensity", intensity, label, more_series)
    off = bounded("offset", offset, 0, 1e9)
    label_trim = int(bounded("label_trim", label_trim, 0, MAX_LABEL))
    xlim = axis_range("x_range", x_range)

    def plot(ax, journal):
        fig, _ = huitu.plot_raman(
            one_or_many(arrays),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            offset=off,
            normalize=normalize,
            legend=legend,
            label_trim=label_trim or None,
            xlim=xlim,
            smart_xlim=smart_xlim,
        )
        return fig

    return Plan(plot, f"Raman plot, {len(arrays)} spectrum(s).")


def ftir(
    wavenumber: list[float],
    signal: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    mode: Literal["transmittance", "absorbance"] = "transmittance",
    offset: float = 0.0,
    legend: LegendMode = "auto",
    x_range: list[float] = [],  # noqa: B006
    smart_xlim: bool = True,
) -> Plan:
    """Draw an FTIR spectrum against wavenumber in cm^-1, with the axis running from high to low.
    Add more spectra in more_series to overlay or stack them.

    wavenumber and signal are required and must have the same length. Each entry of more_series
    has its own y, and its own x or none (then it shares wavenumber). mode only sets the y label:
    "transmittance" (%) or "absorbance". offset is the vertical step between stacked spectra.
    legend picks the legend placement ("none" hides it). x_range is [min, max]; when empty and
    smart_xlim is true, the range is trimmed to the data. Returns a PNG image.
    """
    import huitu

    arrays, names = _spectra("wavenumber", wavenumber, "signal", signal, label, more_series)
    off = bounded("offset", offset, 0, 1e9)
    xlim = axis_range("x_range", x_range)

    def plot(ax, journal):
        fig, _ = huitu.plot_ftir(
            one_or_many(arrays),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            mode=mode,
            offset=off,
            legend=legend,
            xlim=xlim,
            smart_xlim=smart_xlim,
        )
        return fig

    return Plan(plot, f"FTIR plot, {len(arrays)} spectrum(s).")


def uvvis(
    wavelength: list[float],
    absorbance: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    tauc: Literal["none", "direct", "indirect"] = "none",
    x_range: list[float] = [],  # noqa: B006
    smart_xlim: bool = True,
) -> Plan:
    """Draw a UV-Vis absorbance spectrum against wavelength in nm, or a Tauc plot. Add more
    spectra in more_series to overlay them.

    wavelength and absorbance are required and must have the same length. Each entry of
    more_series has its own y, and its own x or none (then it shares wavelength). tauc "none"
    draws the raw spectrum; "direct" draws (alpha*h*nu)^2 against photon energy in eV and
    "indirect" draws (alpha*h*nu)^0.5; the absorbance column stands in for alpha, and
    wavelengths must then be above zero. x_range is [min, max] in the plotted unit (nm, or eV for
    a Tauc plot); when empty and smart_xlim is true, the range is trimmed to the data.
    Returns a PNG image.
    """
    import huitu

    arrays, names = _spectra("wavelength", wavelength, "absorbance", absorbance, label, more_series)
    if tauc != "none" and any(np.any(a[:, 0] <= 0) for a in arrays):
        raise ValueError("wavelength must be above zero for a Tauc plot")
    xlim = axis_range("x_range", x_range)

    def plot(ax, journal):
        fig, _ = huitu.plot_uvvis(
            one_or_many(arrays),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            tauc=False if tauc == "none" else tauc,
            xlim=xlim,
            smart_xlim=smart_xlim,
        )
        return fig

    return Plan(plot, f"UV-Vis plot, {len(arrays)} spectrum(s), tauc={tauc}.")


def pl(
    wavelength: list[float],
    intensity: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    normalize: bool = False,
    offset: float = 0.0,
    legend: LegendMode = "auto",
) -> Plan:
    """Draw a photoluminescence (PL) spectrum (intensity against wavelength in nm). Add more
    spectra in more_series to overlay or stack them.

    wavelength and intensity are required and must have the same length. Each entry of
    more_series has its own y, and its own x or none (then it shares wavelength). normalize
    divides each spectrum by its maximum. offset is the vertical step between stacked spectra.
    legend picks the legend placement ("none" hides it). Returns a PNG image.
    """
    import huitu

    arrays, names = _spectra("wavelength", wavelength, "intensity", intensity, label, more_series)
    off = bounded("offset", offset, 0, 1e9)

    def plot(ax, journal):
        fig, _ = huitu.plot_pl(
            one_or_many(arrays),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            normalize=normalize,
            offset=off,
            legend=legend,
        )
        return fig

    return Plan(plot, f"PL plot, {len(arrays)} spectrum(s).")


def thermal(
    temperature: list[float],
    signal: list[float],
    mode: Literal["tga", "dsc", "both"] = "tga",
    dsc_temperature: list[float] = [],  # noqa: B006
    dsc_signal: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw a thermal analysis curve against temperature in degrees C: TGA (weight %), DSC
    (heat flow), or both on twin y axes.

    temperature and signal are required and must have the same length. mode "tga" and "dsc"
    draw that one curve from temperature and signal. mode "both" draws signal as TGA on the left
    axis and dsc_signal as DSC on the right axis; dsc_signal is then required, and
    dsc_temperature is its own temperature column, or leave it empty to share temperature (then
    dsc_signal must have the same length). dsc_temperature and dsc_signal are not used in other
    modes. Returns a PNG image.
    """
    import huitu

    t = column("temperature", temperature)
    s = column("signal", signal)
    same_length(temperature=t, signal=s)
    dsc = None
    if mode == "both":
        if not dsc_signal:
            raise ValueError("mode 'both' requires dsc_signal")
        ds = column("dsc_signal", dsc_signal)
        dt = column("dsc_temperature", dsc_temperature) if dsc_temperature else t
        if dt.size != ds.size:
            raise ValueError("dsc_temperature and dsc_signal differ in length")
        dsc = np.column_stack([dt, ds])
    elif dsc_signal or dsc_temperature:
        raise ValueError("dsc_temperature and dsc_signal are only used with mode 'both'")

    def plot(ax, journal):
        fig, _ = huitu.plot_thermal(
            np.column_stack([t, s]),
            ax=ax,
            journal=journal,
            mode=mode,
            dsc_data=dsc,
        )
        return fig

    return Plan(plot, f"Thermal analysis plot ({mode}), {t.size} points.")


def operando(
    data: list[list[float]],
    x: list[float] = [],  # noqa: B006
    y: list[float] = [],  # noqa: B006
    xlabel: str = "",
    ylabel: str = "",
    cbar_label: str = "",
    cmap: str = "crameri-batlow",
    log_z: bool = False,
    smooth: float = 0,
    contour_levels: list[float] = [],  # noqa: B006
    contour_count: int = 0,
) -> Plan:
    """Draw an operando evolution map: a stack of spectra as a 2-D heatmap, with the spectral
    axis on x and the perturbation axis (time, potential, temperature) on y.

    data is a table of rows: each row is one spectrum, so the table has M rows (y steps) and N
    columns (x bins), and all rows must have the same length. x has N values and y has M values;
    leave either empty to use index numbers. xlabel is the x axis name (default 2-theta in
    degrees); ylabel and cbar_label name the y axis and the colorbar (empty keeps huitu's
    default or none). cmap is the name of a huitu palette. log_z uses a logarithmic color scale.
    smooth is the sigma of a Gaussian filter, from 0 up to the larger of the table's rows and
    columns (at most 100); 0 turns it off. contour_levels are z values for thin
    white contour lines; alternatively contour_count draws that many automatic levels (0 to 200, used only
    when contour_levels is empty; contour_levels takes at most 200 values). Returns a PNG image.
    """
    import huitu

    z = matrix("data", data)
    m, n = z.shape
    xs = optional_column("x", x)
    ys = optional_column("y", y)
    if xs is not None and xs.size != n:
        raise ValueError(f"x must have {n} values (one per column of data), got {xs.size}")
    if ys is not None and ys.size != m:
        raise ValueError(f"y must have {m} values (one per row of data), got {ys.size}")
    # y・x が大きい順でも、行・列と目盛りが食い違わないよう小さい順に並べ替える
    z, xs, ys, _, _ = ascending_grid(z, xs, ys)
    xl = optional_text("xlabel", xlabel)
    yl = optional_text("ylabel", ylabel)
    cl = optional_text("cbar_label", cbar_label)
    cm = palette(cmap)
    sm = bounded("smooth", smooth, 0, min(100, max(m, n)))
    contour_count = int(bounded("contour_count", contour_count, 0, MAX_CONTOUR_LEVELS))
    levels = None
    if len(contour_levels) > MAX_CONTOUR_LEVELS:
        raise ValueError(
            f"contour_levels has {len(contour_levels)} entries; the limit is {MAX_CONTOUR_LEVELS}"
        )
    if contour_levels:
        levels = column("contour_levels", contour_levels).tolist()
    elif contour_count:
        levels = int(contour_count)

    def plot(ax, journal):
        fig, _ = huitu.plot_operando(
            z,
            x=xs,
            y=ys,
            ax=ax,
            journal=journal,
            cmap=cm,
            xlabel=xl,
            ylabel=yl,
            cbar_label=cl,
            log_z=log_z,
            smooth=sm,
            contour_levels=levels,
        )
        return fig

    return Plan(plot, f"Operando map, {m} spectra by {n} bins.")


def bet(
    relative_pressure: list[float],
    adsorbed_volume: list[float],
    desorbed_volume: list[float] = [],  # noqa: B006
    fit_range: list[float] = [0.05, 0.3],  # noqa: B006
    annotate: bool = True,
    show_desorption: bool = True,
    label: str = "",
    figsize: list[float] = [],  # noqa: B006
) -> Plan:
    """Draw a two-panel BET analysis of an N2 adsorption isotherm: the isotherm (volume adsorbed
    against P/P0) on the left, and the BET linear plot with its fit on the right. The linear
    plot is annotated with the monolayer capacity V_m, the surface area S_BET, the constant C and
    R^2.

    relative_pressure and adsorbed_volume (cm3 STP per g) are required and must have the same
    length. desorbed_volume is the optional desorption branch, with that length too.
    fit_range is the [min, max] of P/P0 used for the BET fit (default [0.05, 0.3]); it must lie
    between 0 and 1, and at least 3 points must fall inside it. annotate prints the fit results
    on the linear plot. show_desorption draws the desorption branch when given. label names the
    dataset in the legend. figsize is [width, height] in inches; empty uses 6.6 by 2.8.
    This tool makes its own two-panel figure, so it cannot be placed in multi_panel_figure.
    Returns a PNG image.
    """
    import huitu

    p = column("relative_pressure", relative_pressure)
    v = column("adsorbed_volume", adsorbed_volume)
    cols = [p, v]
    if desorbed_volume:
        cols.append(column("desorbed_volume", desorbed_volume))
    same_length(**{f"col{i}": c for i, c in enumerate(cols)})
    rng = axis_range("fit_range", fit_range) or (0.05, 0.3)
    lo, hi = sorted(rng)
    if lo <= 0 or hi >= 1:
        raise ValueError("fit_range must lie strictly between 0 and 1")
    inside = int(np.sum((p >= lo) & (p <= hi) & (v > 0)))
    if inside < 3:
        raise ValueError(f"fit_range holds {inside} usable points; at least 3 are needed")
    lab = optional_text("label", label)
    size = None
    if figsize:
        if len(figsize) != 2:
            raise ValueError("figsize must be two numbers: [width, height]")
        size = (number("figsize", figsize[0]), number("figsize", figsize[1]))
        if not all(0 < d <= 30 for d in size):
            raise ValueError("figsize values must be between 0 and 30 inches")

    def plot(ax, journal):
        # 3 つ組（図・軸・指標）で返るので、図だけ取り出す
        fig, _, _ = huitu.plot_bet(
            tuple(cols),
            journal=journal,
            fit_range=(lo, hi),
            figsize=size,
            annotate=annotate,
            show_desorption=show_desorption,
            label=lab,
        )
        return fig

    return Plan(plot, f"BET plot, {p.size} points.")


KINDS = [
    Kind("rietveld_plot", "Rietveld refinement plot", "plot_rietveld", rietveld, panel=False),
    Kind("xrd_plot", "XRD pattern", "plot_xrd", xrd),
    Kind("xps_plot", "XPS spectrum", "plot_xps", xps),
    Kind("raman_plot", "Raman spectrum", "plot_raman", raman),
    Kind("ftir_plot", "FTIR spectrum", "plot_ftir", ftir),
    Kind("uvvis_plot", "UV-Vis spectrum / Tauc plot", "plot_uvvis", uvvis),
    Kind("pl_plot", "Photoluminescence spectrum", "plot_pl", pl),
    Kind("thermal_plot", "TGA / DSC thermal analysis", "plot_thermal", thermal),
    Kind("operando_map_plot", "Operando evolution map", "plot_operando", operando),
    Kind("bet_plot", "BET isotherm and linear plot", "plot_bet", bet, panel=False),
]
