"""general の道具（bar・scatter・line・heatmap・box_violin・radar・density・shap）を確かめる。"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from huitu_mcp import server
from huitu_mcp.kinds.general import Column

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
STYLES = ["default", "nature"]
RNG = np.random.default_rng(0)


def C(name, values):
    return Column(name=name, values=values)


def _png(result) -> bytes:
    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1
    return base64.b64decode(images[0].data)


def _xy(n=40):
    x = np.linspace(0, 10, n)
    return x.tolist(), (2 * x + RNG.normal(0, 1, n)).tolist()


def _call_args():
    """道具ごとの最小の正しい呼び出し。"""
    x, y = _xy()
    return {
        "bar_plot": dict(categories=["a", "b", "c"], groups=[C("g1", [1, 2, 3])]),
        "scatter_plot": dict(x=x, y=y),
        "line_plot": dict(x=x, series=[C("s1", y)]),
        "heatmap_plot": dict(values=[[1, 2, 3], [4, 5, 6]]),
        "box_violin_plot": dict(groups=[C("a", [1, 2, 3, 4]), C("b", [2, 3, 4])]),
        "radar_plot": dict(
            categories=["p", "q", "r"], samples=[C("s1", [1, 2, 3]), C("s2", [3, 1, 2])]
        ),
        "density_plot": dict(x=RNG.normal(size=200).tolist(), y=RNG.normal(size=200).tolist()),
        "shap_plot": dict(
            shap_values=RNG.normal(size=(30, 4)).tolist(), feature_names=["f1", "f2", "f3", "f4"]
        ),
    }


@pytest.mark.parametrize("tool", list(_call_args()))
@pytest.mark.parametrize("journal", STYLES)
def test_every_tool_draws_png(tool, journal):
    result = getattr(server, tool)(**_call_args()[tool], journal=journal)
    assert _png(result).startswith(PNG_MAGIC)
    assert result.content[1].data  # 画像は 2 番目の内容


# ---------- オプション ----------

OPTIONS = [
    ("bar_plot", dict(categories=["a", "b"], groups=[C("x", [1, 2]), C("y", [3, 1])],
                      stacked=True, width=0.5, xlabel="X", ylabel="Y")),
    ("scatter_plot", dict(x=_xy()[0], y=_xy()[1], yerr=[0.5] * 40, xerr=[0.1] * 40, fit=True, label="s", xlabel="X", ylabel="Y")),
    ("scatter_plot", dict(x=_xy()[0], y=_xy()[1], fit=True)),
    ("line_plot", dict(x=[0, 1, 2, 3], series=[C("a", [1, 2, 3, 4]), C("b", [10, 20, 30, 40])],
                       right_axis=["b"], x_name="time", ylabel="L", ylabel_right="R")),
    ("heatmap_plot", dict(values=[[1, -2, 3], [4, 5, -6]], row_labels=["r1", "r2"], column_labels=["a", "b", "c"],
                          annot=True, center=[0], cbar_label="v", cmap="nature-cat")),
    ("heatmap_plot", dict(values=[[1, 2, 3], [4, 5, 6], [7, 8, 10]], mode="contour")),
    ("heatmap_plot", dict(values=[[1, 2, 3], [4, 5, 6], [7, 8, 10]], mode="contourf", center=[5])),
    ("box_violin_plot", dict(values=[1, 2, 3, 4, 2, 3, 4, 5], group_labels=["a"] * 4 + ["b"] * 4, kind="violin", ylabel="v")),
    ("box_violin_plot", dict(groups=[C("a", [1, 2, 3, 4]), C("b", [2, 3, 4])], kind="violin")),
    ("radar_plot", dict(categories=["p", "q", "r", "s"], samples=[C("s1", [1, 2, 3, 4])],
                        normalize="none", fill_alpha=0.5)),
    ("radar_plot", dict(categories=["p", "q", "r"], samples=[C("s1", [1, 2, 3])], normalize="global")),
    ("density_plot", dict(x=RNG.normal(size=200).tolist(), y=RNG.normal(size=200).tolist(), kind="hex", gridsize=15)),
    ("density_plot", dict(x=RNG.normal(size=200).tolist(), y=RNG.normal(size=200).tolist(), kind="scatter_kde",
                          marginal=True, bandwidth=0.5, scatter_alpha=0.5, xlabel="X", ylabel="Y")),
    ("density_plot", dict(x=RNG.normal(size=200).tolist(), y=RNG.normal(size=200).tolist(), marginal=True, levels=5, cmap="viridis")),
    ("shap_plot", dict(shap_values=RNG.normal(size=(30, 4)).tolist(), feature_names=["a", "b", "c", "d"],
                       feature_values=RNG.normal(size=(30, 4)).tolist(), kind="beeswarm", max_features=3)),
    ("shap_plot", dict(shap_values=RNG.normal(size=(30, 4)).tolist(), feature_names=["a", "b", "c", "d"], kind="bar")),
    ("shap_plot", dict(shap_values=RNG.normal(size=(30, 4)).tolist(), feature_names=["a", "b", "c", "d"],
                       feature_values=RNG.normal(size=(30, 4)).tolist(), kind="dependence",
                       dependence_feature="a", dependence_interaction="b")),
]


@pytest.mark.parametrize("tool,args", OPTIONS)
def test_options_draw_png(tool, args):
    assert _png(getattr(server, tool)(**args)).startswith(PNG_MAGIC)


# ---------- 多パネル ----------

PANEL_TOOLS = ["bar_plot", "scatter_plot", "line_plot", "box_violin_plot", "heatmap_plot", "density_plot", "shap_plot"]
# レーダーは極座標の軸が要るので、多パネルの 1 枚にはならない
NOT_PANEL = ["radar_plot"]


@pytest.mark.parametrize("tool", PANEL_TOOLS)
def test_panel_tools_draw_in_multi_panel(tool):
    other = ("bar_plot", _call_args()["bar_plot"])
    result = server.multi_panel_figure(
        [{"tool": tool, "arguments": _call_args()[tool]}, {"tool": other[0], "arguments": other[1]}], journal="nature"
    )
    assert _png(result).startswith(PNG_MAGIC)


def test_line_twin_axis_in_panel():
    ln = dict(x=[0, 1, 2], series=[C("a", [1, 2, 3]), C("b", [3, 2, 1])], right_axis=["b"])
    result = server.multi_panel_figure([{"tool": "line_plot", "arguments": ln}, {"tool": "bar_plot", "arguments": _call_args()["bar_plot"]}])
    assert _png(result).startswith(PNG_MAGIC)


@pytest.mark.parametrize("tool", NOT_PANEL)
def test_non_panel_tools_are_refused_as_panels(tool):
    assert server._KINDS[tool].panel is False
    with pytest.raises(Exception):
        server.multi_panel_figure([{"tool": tool, "arguments": _call_args()[tool]}])


# ---------- 断る ----------

BAD = [
    ("bar_plot", dict(categories=["a", "b"], groups=[C("g", [1, 2, 3])])),
    ("bar_plot", dict(categories=[], groups=[C("g", [1])])),
    ("bar_plot", dict(categories=["a"], groups=[])),
    ("bar_plot", dict(categories=["a"], groups=[C("g", [1]), C("g", [2])])),
    ("bar_plot", dict(categories=["a"], groups=[C("g", [])])),
    ("scatter_plot", dict(x=[1, 2, 3], y=[1, 2])),
    ("scatter_plot", dict(x=[], y=[])),
    ("scatter_plot", dict(x=[1, 2, 3], y=[1, 2, 3], yerr=[1, 1])),
    ("scatter_plot", dict(x=[1, 2, 3], y=[1, 2, 3], yerr=[0, 1, 1], fit=True)),
    ("scatter_plot", dict(x=[1, 1, 1], y=[1, 2, 3], fit=True)),
    ("line_plot", dict(x=[1, 2, 3], series=[C("a", [1, 2])])),
    ("line_plot", dict(x=[1, 2, 3], series=[C("a", [1, 2, 3])], right_axis=["zzz"])),
    ("line_plot", dict(x=[1, 2, 3], series=[C("x", [1, 2, 3])])),
    ("line_plot", dict(x=[1, 2, 3], series=[])),
    ("heatmap_plot", dict(values=[])),
    ("heatmap_plot", dict(values=[[1, 2], [3]])),
    ("heatmap_plot", dict(values=[[1, 2], [3, 4]], row_labels=["a"])),
    ("heatmap_plot", dict(values=[[1, 2], [3, 4]], cmap="no-such-cmap")),
    ("heatmap_plot", dict(values=[[1, 2, 3]], mode="contour")),
    ("heatmap_plot", dict(values=[[1, 2], [3, 4]], center=[1, 2])),
    ("box_violin_plot", dict()),
    ("box_violin_plot", dict(groups=[C("a", [1, 2])], values=[1, 2], group_labels=["a", "a"])),
    ("box_violin_plot", dict(values=[1, 2, 3], group_labels=["a", "b"])),
    ("box_violin_plot", dict(groups=[C("a", [1])], kind="violin")),
    ("radar_plot", dict(categories=["p", "q"], samples=[C("s", [1, 2])])),
    ("radar_plot", dict(categories=["p", "q", "r"], samples=[C("s", [1, 2])])),
    ("radar_plot", dict(categories=["p", "p", "r"], samples=[C("s", [1, 2, 3])])),
    ("density_plot", dict(x=[1, 2, 3], y=[1, 2])),
    ("density_plot", dict(x=[1, 2], y=[1, 2])),
    ("density_plot", dict(x=[], y=[])),
    ("density_plot", dict(x=[1, 2, 3], y=[1, 2, 4], levels=0)),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a"])),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a", "a"])),
    ("shap_plot", dict(shap_values=[], feature_names=["a"])),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a", "b"], feature_values=[[1, 2]])),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a", "b"], kind="dependence", dependence_feature="a")),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a", "b"], feature_values=[[1, 2], [3, 4]],
                       kind="dependence")),
    ("shap_plot", dict(shap_values=[[1, 2], [3, 4]], feature_names=["a", "b"], dependence_feature="q")),
]


@pytest.mark.parametrize("tool,args", BAD)
def test_bad_input_is_refused(tool, args):
    with pytest.raises(ValueError):
        getattr(server, tool)(**args)


# ---------- huitu に届くもの ----------

HUITU = {
    "bar_plot": "plot_bar",
    "scatter_plot": "plot_scatter",
    "line_plot": "plot_line",
    "heatmap_plot": "plot_heatmap",
    "box_violin_plot": "plot_box_violin",
    "radar_plot": "plot_radar",
    "density_plot": "plot_density",
    "shap_plot": "plot_shap",
}


@pytest.mark.parametrize("tool", list(HUITU))
def test_huitu_gets_only_arrays_or_frames(tool, monkeypatch):
    import huitu
    import matplotlib.pyplot as plt
    import pandas as pd

    seen = {}

    def fake(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return plt.figure(), None

    monkeypatch.setattr(huitu, HUITU[tool], fake)
    getattr(server, tool)(**_call_args()[tool])
    assert "save" not in seen["kwargs"]
    # データの位置（先頭の位置引数と、density の y、shap の feature_values）には配列か DataFrame だけが届く
    data = [seen["args"][0]]
    if tool == "density_plot":
        data.append(seen["args"][1])
    data += [seen["kwargs"][k] for k in ("feature_values",) if k in seen["kwargs"]]
    for v in data:
        if v is None:
            continue
        assert not isinstance(v, str)
        assert isinstance(v, (np.ndarray, pd.DataFrame)), type(v)
    # box_violin は x・y に DataFrame の列の名前を渡す（データ本体は DataFrame）
    if tool == "box_violin_plot":
        assert isinstance(seen["args"][0], pd.DataFrame)


def test_density_with_marginal_is_refused_as_a_panel():
    args = dict(_call_args()["density_plot"], marginal=True)
    with pytest.raises(ValueError, match="marginal"):
        server.multi_panel_figure([{"tool": "density_plot", "arguments": args}])
    # 単独の図では描ける
    assert _png(server.density_plot(**args)).startswith(PNG_MAGIC)
