"""電気化学の図。huitu.electrochem を包む。"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from huitu_mcp.core import (
    MAX_SERIES,
    Kind,
    Plan,
    Series,
    axis_range,
    column,
    legend_labels,
    one_or_many,
    optional_column,
    optional_text,
    same_length,
    series_list,
    text,
)


def _positive(name: str, arr: np.ndarray) -> None:
    """対数軸に載せる列は 0 以下の値を断る。"""
    if np.any(arr <= 0):
        raise ValueError(f"{name} must be positive (it is drawn on a log axis)")


# ---------- Nyquist ----------


def nyquist(
    z_real: list[float],
    minus_z_imag: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
    negate_imag: bool = False,
    equal_aspect: bool = True,
) -> Plan:
    """Draw a Nyquist plot (Z' against -Z'') with equal axis scaling. Add more spectra in
    more_series to overlay several samples.

    z_real and minus_z_imag are required and must have the same length. By default minus_z_imag
    must already be -Z'' (positive for a capacitive response). Set negate_imag to true if it holds
    raw Z'' (negative for a capacitive response): the sign is flipped for every spectrum. Each entry
    of more_series has its own y (its -Z'') and its own x (its Z') or none (then it shares z_real).
    label names the first spectrum and each entry's label names its own. equal_aspect keeps the
    x and y scales equal so a semicircle reads as a circle. journal picks a style preset.
    Returns a PNG image.
    """
    import huitu

    zr = column("z_real", z_real)
    zi = column("minus_z_imag", minus_z_imag)
    arrays, names = series_list(zr, zi, more_series, label, "z_real", "minus_z_imag")

    def plot(ax, journal):
        fig, _ = huitu.plot_eis(
            # 1 本なら (x, y) の組、複数なら 2 列の配列の一覧
            (zr, zi) if len(arrays) == 1 else arrays,
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            negate_imag=negate_imag,
            equal_aspect=equal_aspect,
        )
        return fig

    return Plan(plot, f"Nyquist plot, {len(arrays)} spectrum(s), {zr.size} points in the first.")


# ---------- CV ----------


def cv(
    potential: list[float],
    current: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
) -> Plan:
    """Draw cyclic voltammograms: current density against potential, with a dashed zero line.
    Add more curves in more_series to overlay several cycles or scan rates.

    potential (V vs. reference) and current (A/g) are required and must have the same length.
    Each entry of more_series has its own y (current), and its own x (potential) or none (then it
    shares potential). label names the first curve and each entry's label names its own; the legend
    appears when any label is given. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    x = column("potential", potential)
    y = column("current", current)
    arrays, names = series_list(x, y, more_series, label, "potential", "current")

    def plot(ax, journal):
        fig, _ = huitu.plot_cv(
            one_or_many(arrays), ax=ax, journal=journal, labels=legend_labels(names)
        )
        return fig

    return Plan(plot, f"CV plot, {len(arrays)} curve(s).")


# ---------- GCD ----------


def gcd(
    capacity: list[float],
    potential: list[float],
    label: str = "",
    more_series: list[Series] = [],  # noqa: B006
) -> Plan:
    """Draw galvanostatic charge-discharge curves: potential (V) against specific capacity
    (mAh/g). Add more curves in more_series to overlay several rates or cycles.

    capacity and potential are required and must have the same length. Each entry of more_series
    has its own y (potential), and its own x (capacity) or none (then it shares capacity). label
    names the first curve and each entry's label names its own; the legend appears when any label
    is given. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    x = column("capacity", capacity)
    y = column("potential", potential)
    arrays, names = series_list(x, y, more_series, label, "capacity", "potential")

    def plot(ax, journal):
        fig, _ = huitu.plot_gcd(
            one_or_many(arrays), ax=ax, journal=journal, labels=legend_labels(names)
        )
        return fig

    return Plan(plot, f"GCD plot, {len(arrays)} curve(s).")


# ---------- サイクル特性 ----------


def cycle(
    cycle: list[float],
    capacity: list[float],
    coulombic_efficiency: list[float] = [],  # noqa: B006
    show_efficiency: bool = True,
) -> Plan:
    """Draw discharge capacity (mAh/g) against cycle number. If coulombic_efficiency is given it
    is drawn in percent on a right-hand axis (0 to 105).

    cycle and capacity are required and must have the same length. coulombic_efficiency, if given,
    must have that length too. show_efficiency set to false hides the efficiency axis even when
    the column is given. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    c = column("cycle", cycle)
    q = column("capacity", capacity)
    ce = optional_column("coulombic_efficiency", coulombic_efficiency)
    same_length(cycle=c, capacity=q, coulombic_efficiency=ce)
    cols = [c, q] + ([ce] if ce is not None else [])

    def plot(ax, journal):
        fig, _ = huitu.plot_cycle(
            np.column_stack(cols), ax=ax, journal=journal, show_efficiency=show_efficiency
        )
        return fig

    return Plan(plot, f"Cycle plot, {c.size} cycles.")


# ---------- Bode ----------


def bode(
    frequency: list[float],
    magnitude: list[float] = [],  # noqa: B006
    phase: list[float] = [],  # noqa: B006
    z_real: list[float] = [],  # noqa: B006
    z_imag: list[float] = [],  # noqa: B006
    input_format: Literal["magphase", "complex"] = "magphase",
) -> Plan:
    """Draw a Bode plot: |Z| on a log left axis, phase (degrees) on a right axis, against
    frequency (Hz) on a log x axis.

    frequency is required and must be positive. input_format "magphase" (default) takes magnitude
    (|Z| in ohm, positive) and phase (degrees). input_format "complex" takes z_real (Z') and
    z_imag (Z'') instead, and |Z| and the phase are derived. Give only the columns of the chosen
    format; they must have the same length as frequency. journal picks a style preset.
    Returns a PNG image.
    """
    import huitu

    f = column("frequency", frequency)
    _positive("frequency", f)
    if input_format == "magphase":
        if z_real or z_imag:
            raise ValueError("z_real and z_imag are for input_format 'complex'")
        a = column("magnitude", magnitude)
        b = column("phase", phase)
        _positive("magnitude", a)
        same_length(frequency=f, magnitude=a, phase=b)
    else:
        if magnitude or phase:
            raise ValueError("magnitude and phase are for input_format 'magphase'")
        a = column("z_real", z_real)
        b = column("z_imag", z_imag)
        same_length(frequency=f, z_real=a, z_imag=b)
        if np.any(np.hypot(a, b) <= 0):
            raise ValueError("|Z| must be positive (it is drawn on a log axis)")

    def plot(ax, journal):
        fig, _ = huitu.plot_bode(
            (f, a, b), ax=ax, journal=journal, input_format=input_format
        )
        return fig

    return Plan(plot, f"Bode plot, {f.size} points.")


# ---------- Tafel ----------


def tafel(
    log_j: list[float],
    eta: list[float],
    fit: bool = True,
    fit_range: list[float] = [],  # noqa: B006
    label: str = "",
) -> Plan:
    """Draw a Tafel plot: overpotential eta (V) against log10 |j| (j in A/cm^2), with a linear
    fit whose slope is shown in mV/dec.

    log_j and eta are required and must have the same length. fit set to false draws markers
    only. fit_range is [eta_min, eta_max] in V: the fit uses only points inside that window
    (default: all points). label names the data in the legend. journal picks a style preset.
    Returns a PNG image.
    """
    import huitu

    x = column("log_j", log_j)
    y = column("eta", eta)
    same_length(log_j=x, eta=y)
    window = axis_range("fit_range", fit_range)
    if window is not None:
        window = tuple(sorted(window))
        inside = int(np.sum((y >= window[0]) & (y <= window[1])))
        if inside < 2:
            raise ValueError(f"fit_range holds {inside} point(s) of eta; at least 2 are needed")
    name = optional_text("label", label)

    def plot(ax, journal):
        fig, _ = huitu.plot_tafel(
            (x, y), ax=ax, journal=journal, fit=fit, fit_range=window, label=name
        )
        return fig

    return Plan(plot, f"Tafel plot, {x.size} points.")


# ---------- dQ/dV ----------


class DqdvCycle(BaseModel):
    """One more cycle for a dQ/dV plot."""

    model_config = ConfigDict(extra="forbid")

    capacity: list[float] = Field(description="Capacity values (charge, or the single trace) of this cycle.")
    voltage: list[float] = Field(
        default=[], description="Own voltage values. Leave empty to share the tool's voltage column."
    )
    discharge_capacity: list[float] = Field(
        default=[], description="Optional discharge capacity; drawn as a second trace after the charge trace."
    )
    label: str = Field(default="", description="Legend label of the first trace.")
    discharge_label: str = Field(default="", description="Legend label of the discharge trace.")


def dqdv(
    voltage: list[float],
    capacity: list[float],
    discharge_capacity: list[float] = [],  # noqa: B006
    label: str = "",
    discharge_label: str = "",
    more_cycles: list[DqdvCycle] = [],  # noqa: B006
    smooth: Literal["savgol", "none"] = "savgol",
    window: int = 11,
    polyorder: int = 3,
    xlabel: str = "",
    ylabel: str = "",
    show_zero: bool = True,
) -> Plan:
    """Draw differential capacity dQ/dV against voltage from voltage-capacity traces; redox
    plateaus appear as peaks. Add more cycles in more_cycles to overlay them.

    voltage and capacity (mAh/g) are required and must have the same length. discharge_capacity,
    if given, is a second capacity trace on the same voltage column (charge in capacity, discharge
    here); it is drawn as its own curve. Each entry of more_cycles has its own capacity, and its
    own voltage or none (then it shares voltage), optionally its own discharge_capacity. Traces
    are drawn in order: charge then discharge of the first cycle, then of each more_cycles entry.
    label and discharge_label name them in the legend, as do the same fields of each entry.
    smooth "savgol" (default) applies a Savitzky-Golay filter before differentiating, "none" uses
    the raw derivative (noisy on real data). window is the odd filter length (3 or more) and
    polyorder the polynomial order (less than window). xlabel and ylabel replace the default axis
    names; show_zero draws a thin zero line. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    if len(more_cycles) > MAX_SERIES:
        raise ValueError(f"more_cycles has {len(more_cycles)} entries; the limit is {MAX_SERIES}")
    if window < 3 or window % 2 == 0 or window > 1001:
        raise ValueError("window must be an odd integer from 3 to 1001")
    if not 0 <= polyorder < window:
        raise ValueError("polyorder must be 0 or more and less than window")

    v = column("voltage", voltage)
    if v.size < 2:
        raise ValueError("voltage needs at least 2 points")
    traces: list[tuple[np.ndarray, ...]] = []
    names: list[str] = []

    def add(prefix: str, vv, cap, dis, lab, dis_lab):
        q = column(f"{prefix}capacity", cap)
        same_length(**{f"{prefix}voltage": vv, f"{prefix}capacity": q})
        cols = [vv, q]
        names.append(text(f"{prefix}label", lab))
        if dis:
            d = column(f"{prefix}discharge_capacity", dis)
            same_length(**{f"{prefix}voltage": vv, f"{prefix}discharge_capacity": d})
            cols.append(d)
            names.append(text(f"{prefix}discharge_label", dis_lab))
        traces.append(tuple(cols))

    add("", v, capacity, discharge_capacity, label, discharge_label)
    for i, c in enumerate(more_cycles):
        vv = column(f"more_cycles[{i}].voltage", c.voltage) if c.voltage else v
        if vv.size < 2:
            raise ValueError(f"more_cycles[{i}].voltage needs at least 2 points")
        add(f"more_cycles[{i}].", vv, c.capacity, c.discharge_capacity, c.label, c.discharge_label)

    x_name = optional_text("xlabel", xlabel)
    y_name = optional_text("ylabel", ylabel)
    # 軸名は指定があるときだけ渡す（huitu の既定の軸名を使う）
    extra = {}
    if x_name:
        extra["xlabel"] = x_name
    if y_name:
        extra["ylabel"] = y_name
    smoothing = "savgol" if smooth == "savgol" else None

    def plot(ax, journal):
        fig, _ = huitu.plot_dqdv(
            list(traces),
            ax=ax,
            journal=journal,
            labels=legend_labels(names),
            smooth=smoothing,
            window=window,
            polyorder=polyorder,
            show_zero=show_zero,
            **extra,
        )
        return fig

    return Plan(plot, f"dQ/dV plot, {len(names)} trace(s).")


KINDS = [
    Kind("nyquist_plot", "Nyquist plot (EIS)", "plot_eis", nyquist),
    Kind("cv_plot", "Cyclic voltammogram", "plot_cv", cv),
    Kind("gcd_plot", "Galvanostatic charge-discharge", "plot_gcd", gcd),
    Kind("cycle_plot", "Cycling performance", "plot_cycle", cycle),
    Kind("bode_plot", "Bode plot (EIS)", "plot_bode", bode),
    Kind("tafel_plot", "Tafel plot", "plot_tafel", tafel),
    Kind("dqdv_plot", "Differential capacity (dQ/dV)", "plot_dqdv", dqdv),
]
