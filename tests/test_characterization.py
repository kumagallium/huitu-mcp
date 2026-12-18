"""測定（キャラクタリゼーション）の道具を確かめる。"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from huitu_mcp import server
from huitu_mcp.core import Series

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
STYLES = ["default", "nature"]


def _png(result) -> bytes:
    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1
    return base64.b64decode(images[0].data)


def _peak(x, c, w=0.1):
    return np.exp(-((x - c) ** 2) / w)


X = np.linspace(280, 300, 120)
Y = (_peak(X, 288, 1.0) + 0.1 * X / 300).tolist()
XL = X.tolist()
WL = np.linspace(300, 800, 150)
ABS = (1 / (1 + np.exp(-(WL - 500) / 15))).tolist()


def _bet():
    p = np.linspace(0.02, 0.95, 30)
    v = 100 * 20 * p / ((1 - p) * (1 + 19 * p))
    return p.tolist(), v.tolist()


# 道具名 -> 既定の呼び出し引数
def _calls():
    p, v = _bet()
    return {
        "xps_plot": dict(binding_energy=XL, intensity=Y),
        "raman_plot": dict(raman_shift=XL, intensity=Y),
        "ftir_plot": dict(wavenumber=XL, signal=Y),
        "uvvis_plot": dict(wavelength=WL.tolist(), absorbance=ABS),
        "pl_plot": dict(wavelength=XL, intensity=Y),
        "thermal_plot": dict(temperature=XL, signal=Y),
        "operando_map_plot": dict(data=np.random.default_rng(0).random((6, 8)).tolist()),
        "bet_plot": dict(relative_pressure=p, adsorbed_volume=v),
    }


CALLS = _calls()
# bet は自分で 2 枚組の図を作るので、多パネルの 1 枚にはならない
PANEL_TOOLS = [n for n in CALLS if n != "bet_plot"]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("name", list(CALLS))
def test_each_tool_draws_png(name, style):
    result = getattr(server, name)(**CALLS[name], journal=style)
    assert _png(result).startswith(PNG_MAGIC)


def test_xps_with_baseline_and_fits():
    y = np.asarray(Y)
    r = server.xps_plot(
        XL,
        Y,
        baseline_y=(0.1 * np.ones_like(y)).tolist(),
        fits=[Series(y=(0.5 * y).tolist(), label="C-C"), Series(y=(0.3 * y).tolist(), x=XL)],
    )
    assert _png(r).startswith(PNG_MAGIC)


def test_overlay_options_for_spectra():
    more = [Series(y=Y, label="b")]
    assert _png(server.raman_plot(XL, Y, label="a", more_series=more, legend="best", label_trim=0)).startswith(PNG_MAGIC)
    assert _png(server.ftir_plot(XL, Y, label="a", more_series=more, mode="absorbance", offset=0.5)).startswith(PNG_MAGIC)
    assert _png(server.pl_plot(XL, Y, label="a", more_series=more, normalize=True, offset=0.2)).startswith(PNG_MAGIC)
    assert _png(
        server.uvvis_plot(WL.tolist(), ABS, label="a", more_series=[Series(y=ABS)], tauc="indirect", x_range=[1.5, 4])
    ).startswith(PNG_MAGIC)


def test_thermal_modes():
    assert _png(server.thermal_plot(XL, Y, mode="dsc")).startswith(PNG_MAGIC)
    both = server.thermal_plot(XL, Y, mode="both", dsc_signal=Y)
    assert _png(both).startswith(PNG_MAGIC)
    with pytest.raises(ValueError):
        server.thermal_plot(XL, Y, mode="both")
    with pytest.raises(ValueError):
        server.thermal_plot(XL, Y, mode="tga", dsc_signal=Y)


def test_operando_options():
    data = (np.random.default_rng(1).random((6, 8)) + 0.1).tolist()
    r = server.operando_map_plot(
        data,
        x=list(range(8)),
        y=list(range(6)),
        xlabel="x",
        ylabel="time",
        cbar_label="I",
        cmap="viridis6",
        log_z=True,
        smooth=1,
        contour_count=3,
    )
    assert _png(r).startswith(PNG_MAGIC)
    with pytest.raises(ValueError):
        server.operando_map_plot(data, x=[1, 2])
    with pytest.raises(ValueError):
        server.operando_map_plot(data, cmap="no-such-palette")


def test_bet_options():
    p, v = _bet()
    r = server.bet_plot(
        p, v, desorbed_volume=[a * 1.05 for a in v], fit_range=[0.05, 0.25], label="S1", figsize=[6, 3], annotate=False
    )
    assert _png(r).startswith(PNG_MAGIC)
    with pytest.raises(ValueError):
        server.bet_plot(p, v, fit_range=[0.0, 0.3])


@pytest.mark.parametrize("name", PANEL_TOOLS)
def test_panel_tools_in_multi_panel(name):
    r = server.multi_panel_figure([{"tool": name, "arguments": CALLS[name]}, {"tool": name, "arguments": CALLS[name]}])
    assert _png(r).startswith(PNG_MAGIC)


def test_operando_is_a_panel_tool():
    assert server._KINDS["operando_map_plot"].panel is True


def test_bet_is_not_a_panel_tool():
    assert server._KINDS["bet_plot"].panel is False
    with pytest.raises(Exception):
        server.multi_panel_figure([{"tool": "bet_plot", "arguments": CALLS["bet_plot"]}])


def test_rejects_bad_columns():
    with pytest.raises(ValueError):
        server.raman_plot([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        server.xps_plot([], [])
    with pytest.raises(ValueError):
        server.ftir_plot(XL, Y, more_series=[Series(y=[1, 2])])
    with pytest.raises(ValueError):
        server.uvvis_plot([0, 1, 2], [1, 2, 3], tauc="direct")
    with pytest.raises(ValueError):
        server.bet_plot([0.1, 0.2], [1, 2, 3])


@pytest.mark.parametrize("name", list(CALLS))
def test_huitu_receives_arrays_and_no_save(name, monkeypatch):
    import huitu

    kind = server._KINDS[name]
    seen = {}

    def fake(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        return (fig, (ax, ax), {}) if name == "bet_plot" else (fig, ax)

    monkeypatch.setattr(huitu, kind.huitu, fake)
    getattr(server, name)(**CALLS[name])

    def is_data(v):
        if isinstance(v, np.ndarray):
            return True
        return isinstance(v, (list, tuple)) and len(v) > 0 and all(is_data(i) for i in v)

    assert not isinstance(seen["args"][0], str)
    assert is_data(seen["args"][0])
    assert seen["kwargs"].get("save") is None
    for key, value in seen["kwargs"].items():
        assert not (isinstance(value, str) and key in ("data", "dsc_data", "baseline", "x", "y"))
    for key in ("dsc_data", "baseline", "x", "y"):
        value = seen["kwargs"].get(key)
        assert value is None or is_data(value)
