"""advanced の道具（分布・比較・構成・operando）を確かめる。"""

from __future__ import annotations

import base64

import numpy as np
import pandas as pd
import pytest

from huitu_mcp import server
from huitu_mcp.kinds import advanced

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JOURNALS = ["default", "nature"]


def _png(result) -> bytes:
    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1
    assert images[0].mimeType == "image/png"
    return base64.b64decode(images[0].data)


# ---------- 作り物のデータ ----------

_rng = np.random.default_rng(0)
X_LABELS = ["2019", "2020", "2021", "2022"]
SERIES = [
    {"name": "A", "values": [3.0, 4.0, 2.0, 5.0]},
    {"name": "B", "values": [1.0, 2.0, 6.0, 3.0]},
    {"name": "C", "values": [2.0, 5.0, 1.0, 4.0]},
]


def _heat(m: int = 12, n: int = 40):
    x = np.linspace(10, 50, n)
    y = np.linspace(0, 1, m)
    z = [[float(np.exp(-((xi - (20 + 15 * yi)) ** 2) / 4) + 0.05) for xi in x] for yi in y]
    return z, x.tolist(), y.tolist()


# 各道具の「必須の引数だけ」の呼び出し
def _cases():
    z, x, y = _heat()
    return {
        "ridgeline_plot": dict(distributions=[_rng.normal(m, 1, 60).tolist() for m in (0, 1, 2)]),
        "dumbbell_plot": dict(categories=["a", "b", "c"], start=[1.0, 2.0, 3.0], end=[2.0, 1.0, 5.0]),
        "slope_plot": dict(data=SERIES, x_labels=X_LABELS),
        "bump_plot": dict(data=SERIES, x_labels=X_LABELS),
        "parallel_coordinates_plot": dict(
            columns=[{"name": f"c{i}", "values": _rng.normal(size=20).tolist()} for i in range(4)]
        ),
        "waffle_plot": dict(values=[50.0, 30.0, 20.0]),
        "streamgraph_plot": dict(x=[0.0, 1.0, 2.0, 3.0], series=SERIES),
        "connected_scatter_plot": dict(x=[1.0, 2.0, 3.0, 2.5], y=[1.0, 3.0, 2.0, 0.5]),
        "operando_waterfall_plot": dict(data=z),
        "operando_echem_plot": dict(data=z, x=x, y=y, echem=np.linspace(3.0, 4.0, 12).tolist()),
        "operando_surface_plot": dict(data=z),
        "operando_diffmap_plot": dict(data=z),
        "operando_peak_evolution_plot": dict(y=[0.0, 1.0, 2.0, 3.0], series=SERIES),
        "operando_contour_plot": dict(data=z),
    }


# 自分で 2 枚組・3 次元の図を組む 2 つは、多パネルの 1 枚にはならない
PANEL_FALSE = {
    "operando_echem_plot",
    "operando_surface_plot",
}
CASES = _cases()


# ---------- 描ける ----------


@pytest.mark.parametrize("journal", JOURNALS)
@pytest.mark.parametrize("tool", list(CASES))
def test_tool_draws_png(tool, journal):
    result = getattr(server, tool)(**CASES[tool], journal=journal)
    assert _png(result).startswith(PNG_MAGIC)


def test_every_kind_is_registered_with_expected_panel_flag():
    assert {k.name for k in advanced.KINDS} == set(CASES)
    for k in advanced.KINDS:
        assert k.panel == (k.name not in PANEL_FALSE), k.name


# ---------- 主なオプション ----------

_Z, _X, _Y = _heat()
OPTION_CASES = {
    "ridgeline_plot": dict(
        distributions=[[1.0, 2.0, 3.0, 2.5], [2.0, 3.0, 4.0, 5.0]], labels=["x", "y"], palette="ggsci-npg",
        overlap=0.5, bw=0.4, fill=False, line_color="red", show_points=True, xlabel="value",
    ),
    "dumbbell_plot": dict(
        categories=["a", "b"], start=[1.0, 2.0], end=[3.0, 1.0], start_color="blue", end_color="#ff0000",
        start_label="s", end_label="e", connector_color="gray", marker_size=30, sort_by="none", xlabel="v",
    ),
    "slope_plot": dict(
        data=SERIES, x_labels=X_LABELS, palette="ggsci-nejm", highlight=["A"], muted_color="#cccccc",
        linewidth=2.0, marker_size=20, annotate_ends=False, ylabel="y",
    ),
    "bump_plot": dict(
        data=SERIES, x_labels=X_LABELS, palette="ggsci-npg", higher_is_better=False, linewidth=2.0,
        marker_size=30, annotate_ends=False,
    ),
    "parallel_coordinates_plot": dict(
        columns=[{"name": n, "values": [float(i + j) for j in range(6)]} for i, n in enumerate("abcd")],
        color_by="d", palette="met-hiroshige", alpha=0.5, linewidth=2.0, normalize=False,
    ),
    "waffle_plot": dict(
        values=[1.0, 2.0, 3.0], labels=["x", "y", "z"], rows=5, cols=8, palette="ggsci-npg", gap=0.2,
    ),
    "streamgraph_plot": dict(
        x=[0.0, 1.0, 2.0, 3.0], series=SERIES, palette="ggsci-npg", baseline="sym", alpha=0.5,
        xlabel="t", ylabel="n",
    ),
    "connected_scatter_plot": dict(
        x=[1.0, 2.0, 3.0], y=[1.0, 2.0, 1.5], label="one",
        more_series=[{"y": [2.0, 1.0, 0.5], "label": "two"}], palette="ggsci-npg", arrow_scale=2.0,
        annotate_first_last=False, xlabel="x", ylabel="y",
    ),
    "operando_waterfall_plot": dict(
        data=_Z, x=_X, y=_Y, cmap="crameri-batlow", stagger=0.5, auto_stagger=True, linewidth=1.5,
        fill=True, fill_alpha=0.5, xlabel="x", ylabel="y", cbar_label="t", every=2, figsize=[5.0, 4.0],
    ),
    "operando_echem_plot": dict(
        data=_Z, x=_X, y=_Y, echem=np.linspace(3, 4, 12).tolist(), cmap="met-hiroshige", xlabel="x",
        ylabel="t", echem_xlabel="V", cbar_label="I", width_ratios=[2.0, 1.0], echem_color="green",
        contour_levels=[0.3, 0.6], log_z=True,
    ),
    "operando_surface_plot": dict(
        data=_Z, x=_X, y=_Y, cmap="met-hiroshige", elev=40.0, azim=-30.0, xlabel="x", ylabel="y",
        zlabel="z", stride=2,
    ),
    "operando_diffmap_plot": dict(
        data=_Z, x=_X, y=_Y, reference_index=3, cmap="ft-diverging", xlabel="x", ylabel="y",
        cbar_label="d", symmetric=False,
    ),
    "operando_peak_evolution_plot": dict(
        y=[0.0, 1.0, 2.0, 3.0], series=SERIES, palette="ggsci-nejm", markers=False, marker_size=10.0,
        linewidth=2.0, xlabel="t", ylabel="p", legend_loc="upper left",
    ),
    "operando_contour_plot": dict(
        data=_Z, x=_X, y=_Y, cmap="crameri-batlow", levels=6, filled=False, reference_peaks=[25.0, 35.0],
        xlabel="x", ylabel="y", cbar_label="c",
    ),
}


@pytest.mark.parametrize("tool", list(OPTION_CASES))
def test_tool_draws_with_options(tool):
    assert _png(getattr(server, tool)(**OPTION_CASES[tool])).startswith(PNG_MAGIC)


def test_diffmap_with_reference_spectrum():
    args = dict(CASES["operando_diffmap_plot"], reference_spectrum=[0.1] * 40)
    assert _png(server.operando_diffmap_plot(**args)).startswith(PNG_MAGIC)


def test_parallel_with_group_labels():
    cols = CASES["parallel_coordinates_plot"]["columns"]
    args = dict(columns=cols, group_labels=["g1", "g2"] * 10)
    assert _png(server.parallel_coordinates_plot(**args)).startswith(PNG_MAGIC)


# ---------- 多パネル ----------


@pytest.mark.parametrize("tool", [t for t in CASES if t not in PANEL_FALSE])
def test_panel_tools_draw_in_multi_panel(tool):
    panels = [{"tool": tool, "arguments": CASES[tool]}, {"tool": "waffle_plot", "arguments": CASES["waffle_plot"]}]
    result = server.multi_panel_figure(panels)
    assert _png(result).startswith(PNG_MAGIC)


@pytest.mark.parametrize("tool", sorted(PANEL_FALSE))
def test_non_panel_tools_are_refused_in_multi_panel(tool):
    with pytest.raises(Exception):
        server.multi_panel_figure([{"tool": tool, "arguments": CASES[tool]}])


# ---------- 断る ----------

BAD = [
    ("ridgeline_plot", dict(distributions=[])),
    ("ridgeline_plot", dict(distributions=[[1.0, 2.0], []])),
    ("ridgeline_plot", dict(distributions=[[1.0, 2.0]], labels=["a", "b"])),
    ("ridgeline_plot", dict(distributions=[[1.0, 2.0]], palette="no-such")),
    ("ridgeline_plot", dict(distributions=[[1.0, 2.0]], line_color="notacolor")),
    ("ridgeline_plot", dict(distributions=[[1.0, float("nan")]])),
    ("dumbbell_plot", dict(categories=["a"], start=[1.0, 2.0], end=[1.0, 2.0])),
    ("dumbbell_plot", dict(categories=["a", "b"], start=[1.0, 2.0], end=[1.0])),
    ("dumbbell_plot", dict(categories=[], start=[1.0], end=[1.0])),
    ("slope_plot", dict(data=SERIES, x_labels=["a", "b"])),
    ("slope_plot", dict(data=SERIES, x_labels=["a"])),
    ("slope_plot", dict(data=[], x_labels=["a", "b"])),
    ("slope_plot", dict(data=[SERIES[0], dict(SERIES[0])], x_labels=X_LABELS)),
    ("slope_plot", dict(data=SERIES, x_labels=X_LABELS, highlight=["Z"])),
    ("slope_plot", dict(data=[{"name": "A", "values": [1.0, 2.0]}, {"name": "B", "values": [1.0]}], x_labels=["a", "b"])),
    ("bump_plot", dict(data=SERIES, x_labels=["a", "b"])),
    ("parallel_coordinates_plot", dict(columns=[SERIES[0]])),
    ("parallel_coordinates_plot", dict(columns=[SERIES[0], {"name": "Z", "values": [1.0]}])),
    ("parallel_coordinates_plot", dict(columns=SERIES, color_by="Z")),
    ("parallel_coordinates_plot", dict(columns=SERIES[:2], color_by="A")),
    ("parallel_coordinates_plot", dict(columns=SERIES, color_by="A", group_labels=["x"] * 4)),
    ("parallel_coordinates_plot", dict(columns=SERIES, group_labels=["x"])),
    ("waffle_plot", dict(values=[])),
    ("waffle_plot", dict(values=[0.0, 0.0])),
    ("waffle_plot", dict(values=[1.0, -1.0])),
    ("waffle_plot", dict(values=[1.0, 2.0], labels=["a"])),
    ("waffle_plot", dict(values=[1.0], rows=0)),
    ("streamgraph_plot", dict(x=[0.0, 1.0], series=SERIES)),
    ("streamgraph_plot", dict(x=[], series=[])),
    ("connected_scatter_plot", dict(x=[1.0, 2.0], y=[1.0])),
    ("connected_scatter_plot", dict(x=[], y=[])),
    ("connected_scatter_plot", dict(x=[1.0, 2.0], y=[1.0, 2.0], more_series=[{"y": [1.0, 2.0, 3.0]}])),
    ("operando_waterfall_plot", dict(data=[])),
    ("operando_waterfall_plot", dict(data=[[1.0, 2.0], [1.0]])),
    ("operando_waterfall_plot", dict(data=_Z, x=[1.0, 2.0])),
    ("operando_waterfall_plot", dict(data=_Z, y=[1.0, 2.0])),
    ("operando_waterfall_plot", dict(data=_Z, figsize=[5.0])),
    ("operando_waterfall_plot", dict(data=_Z, every=0)),
    ("operando_echem_plot", dict(data=_Z, x=_X, y=_Y, echem=[1.0, 2.0])),
    ("operando_echem_plot", dict(data=_Z, x=_X[:-1], y=_Y, echem=[1.0] * 12)),
    ("operando_echem_plot", dict(data=_Z, x=[], y=_Y, echem=[1.0] * 12)),
    ("operando_echem_plot", dict(data=_Z, x=_X, y=_Y, echem=[1.0] * 12, contour_levels=[2.0, 1.0])),
    ("operando_surface_plot", dict(data=[[1.0, 2.0], [1.0]])),
    ("operando_surface_plot", dict(data=_Z, x=[1.0])),
    ("operando_diffmap_plot", dict(data=_Z, reference_index=99)),
    ("operando_diffmap_plot", dict(data=_Z, reference_spectrum=[1.0, 2.0])),
    ("operando_peak_evolution_plot", dict(y=[0.0, 1.0], series=SERIES)),
    ("operando_peak_evolution_plot", dict(y=[], series=SERIES)),
    ("operando_contour_plot", dict(data=[])),
    ("operando_contour_plot", dict(data=_Z, levels=1)),
    ("operando_contour_plot", dict(data=_Z, x=[1.0])),
]


@pytest.mark.parametrize("tool,args", BAD)
def test_bad_input_is_refused(tool, args):
    with pytest.raises(ValueError):
        getattr(server, tool)(**args)


# ---------- huitu には配列・dict・DataFrame だけが届き、save は渡らない ----------

_calls: dict = {}


def _spy(name):
    import matplotlib.pyplot as plt

    def fake(*args, **kwargs):
        _calls[name] = (args, kwargs)
        fig, ax = plt.subplots()
        return fig, ax

    return fake


HUITU_NAMES = {
    "ridgeline_plot": "plot_ridgeline",
    "dumbbell_plot": "plot_dumbbell",
    "slope_plot": "plot_slope",
    "bump_plot": "plot_bump",
    "parallel_coordinates_plot": "plot_parallel",
    "waffle_plot": "plot_waffle",
    "streamgraph_plot": "plot_streamgraph",
    "connected_scatter_plot": "plot_connected_scatter",
    "operando_waterfall_plot": "plot_operando_waterfall",
    "operando_echem_plot": "plot_operando_xrd_echem",
    "operando_surface_plot": "plot_operando_3d_surface",
    "operando_diffmap_plot": "plot_operando_diffmap",
    "operando_peak_evolution_plot": "plot_operando_peak_evolution",
    "operando_contour_plot": "plot_operando_contour",
}


def _allowed(v) -> bool:
    if isinstance(v, (np.ndarray, pd.DataFrame, bool, int, float, type(None))):
        return True
    if isinstance(v, str):
        return False  # 文字列は、データの位置ではファイルのパスとして読まれる
    if isinstance(v, dict):
        return all(isinstance(k, str) and _allowed(x) for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return all(isinstance(x, (str, float, int, np.ndarray)) for x in v)
    return False


@pytest.mark.parametrize("tool", list(HUITU_NAMES))
def test_huitu_receives_arrays_only_and_no_save(tool, monkeypatch):
    import huitu

    _calls.clear()
    monkeypatch.setattr(huitu, HUITU_NAMES[tool], _spy(tool))
    getattr(server, tool)(**CASES[tool])
    args, kwargs = _calls[tool]
    assert "save" not in kwargs
    # 1 つ目の位置引数（データ）に文字列は届かない
    for a in args:
        assert not isinstance(a, str), a
    # データを受ける引数は配列・dict・DataFrame（ラベルや題の引数だけが文字・文字の一覧）
    assert _allowed(args[0]) or isinstance(args[0], list)
    for k in ("echem", "reference", "series", "data", "distributions"):
        if k in kwargs:
            assert not isinstance(kwargs[k], str)


def test_parallel_gets_a_dataframe(monkeypatch):
    import huitu

    monkeypatch.setattr(huitu, "plot_parallel", _spy("p"))
    server.parallel_coordinates_plot(**CASES["parallel_coordinates_plot"])
    assert isinstance(_calls["p"][0][0], pd.DataFrame)


def test_dict_series_reach_huitu_as_dict_of_arrays(monkeypatch):
    import huitu

    monkeypatch.setattr(huitu, "plot_slope", _spy("s"))
    server.slope_plot(**CASES["slope_plot"])
    data = _calls["s"][0][0]
    assert list(data) == ["A", "B", "C"]
    assert all(isinstance(v, np.ndarray) for v in data.values())
