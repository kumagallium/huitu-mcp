"""点検で見つかった欠陥の回帰テスト。重い入力は、描く前に ValueError で断られること。"""

from __future__ import annotations

import time

import numpy as np
import pytest

from huitu_mcp import server
from huitu_mcp.core import bounded, labels

# 断るまでに許す時間（秒）。重い入力が描画まで進んでいれば、これを大きく超える
FAST = 10


def _heat(m=6, n=8):
    return np.random.default_rng(0).random((m, n)).tolist()


def _refuses(fn, match):
    t = time.monotonic()
    with pytest.raises(ValueError, match=match):
        fn()
    assert time.monotonic() - t < FAST


# 1. 出力の大きさ
def test_label_far_outside_axes_is_refused_by_size():
    region = {"label": "A", "x": [20000, 20001, 20000], "y": [0, 0, 1]}
    _refuses(lambda: server.pourbaix_plot(regions=[region]), "figure would be .* px")


def test_multi_panel_4x3_is_not_refused():
    panels = [{"tool": "cv_plot", "arguments": {"potential": [0, 1, 2], "current": [0, 1, 0]}}] * 12
    server.multi_panel_figure(panels=panels, columns=4)


# 2. smooth
@pytest.mark.parametrize("smooth", [-1, 101, 9])
def test_operando_map_smooth_limits(smooth):
    _refuses(lambda: server.operando_map_plot(data=_heat(6, 8), smooth=smooth), "smooth")


# 3. 等高線の本数
def test_contour_counts_are_limited():
    _refuses(lambda: server.operando_map_plot(data=_heat(), contour_count=201), "contour_count")
    _refuses(lambda: server.operando_map_plot(data=_heat(), contour_levels=list(range(201))), "contour_levels")
    n = 3
    kw = dict(data=_heat(n, 8), x=list(range(8)), y=list(range(n)), echem=[1.0] * n)
    _refuses(
        lambda: server.operando_echem_plot(contour_levels=[float(i) for i in range(201)], **kw),
        "contour_levels",
    )


# 4. annot
def test_heatmap_annot_cell_limit():
    big = np.ones((51, 51)).tolist()
    _refuses(lambda: server.heatmap_plot(values=big, annot=True), "2500")
    server.heatmap_plot(values=big, annot=False)


# 5. fmt
@pytest.mark.parametrize("fmt", [".2g", ".1f", ",d", ".0%", "8.3e", "+.2f", "99.99f"])
def test_heatmap_fmt_accepted(fmt):
    from huitu_mcp.kinds.general import _number_format

    assert _number_format(fmt) == fmt


@pytest.mark.parametrize("fmt", ["1000000000f", ".1000f", "x", "", "<8.2f", ".2g\n", "100f", "{}"])
def test_heatmap_fmt_refused(fmt):
    _refuses(lambda: server.heatmap_plot(values=[[1.0, 2.0]], annot=True, fmt=fmt), "fmt")


# 6. CIF
def _cif(rows: str, group="F m -3m") -> str:
    return (
        "data_x\n_cell_length_a 10\n_cell_length_b 10\n_cell_length_c 10\n_cell_angle_alpha 90\n"
        f"_cell_angle_beta 90\n_cell_angle_gamma 90\n_symmetry_space_group_name_H-M '{group}'\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n"
        "_atom_site_fract_y\n_atom_site_fract_z\n" + rows
    )


def test_crystal_heavy_general_positions_are_refused_quickly():
    pytest.importorskip("ase")
    rng = np.random.default_rng(1)
    rows = "".join(f"A{i} C {rng.random():.5f} {rng.random():.5f} {rng.random():.5f}\n" for i in range(50))
    _refuses(lambda: server.crystal_structure_plot(cif=_cif(rows)), "atoms")


def test_crystal_refuses_large_text_and_many_site_rows():
    pytest.importorskip("ase")
    _refuses(lambda: server.crystal_structure_plot(cif=_cif("# " + "x" * 200_001)), "larger than")
    rows = "".join(f"A{i} C 0.1 0.2 0.3\n" for i in range(501))
    _refuses(lambda: server.crystal_structure_plot(cif=_cif(rows, "P 1")), "atom sites")


# 7. 描画の大きさに効く数
@pytest.mark.parametrize(
    "call",
    [
        lambda: server.operando_peak_evolution_plot(y=[0, 1], series=[{"name": "a", "values": [1, 2]}], linewidth=1e15),
        lambda: server.operando_peak_evolution_plot(y=[0, 1], series=[{"name": "a", "values": [1, 2]}], marker_size=1e30),
        lambda: server.connected_scatter_plot(x=[0, 1, 2], y=[0, 1, 0], arrow_scale=1e9),
        lambda: server.operando_waterfall_plot(data=_heat(), stagger=1e10),
        lambda: server.operando_waterfall_plot(data=_heat(), offset=1e10),
        lambda: server.operando_waterfall_plot(data=_heat(), linewidth=1e9),
        lambda: server.band_structure_plot(kpath=[0, 1], bands=[[0, 1]], linewidth=1e9),
        lambda: server.xrd_plot(two_theta=[10, 20], intensity=[1, 2], offset=1e10),
        lambda: server.raman_plot(raman_shift=[10, 20], intensity=[1, 2], offset=1e10),
        lambda: server.ftir_plot(wavenumber=[10, 20], signal=[1, 2], offset=1e10),
        lambda: server.pl_plot(wavelength=[10, 20], intensity=[1, 2], offset=1e10),
        lambda: server.density_plot(x=[0, 1, 2, 3], y=[0, 1, 0, 1], bandwidth=1e9),
        lambda: server.crystal_structure_plot(cif=_cif("A C 0 0 0\n", "P 1"), radii=1e9),
    ],
)
def test_drawing_size_numbers_are_bounded(call):
    _refuses(call, "linewidth|marker_size|arrow_scale|stagger|offset|bandwidth|radii")


def test_bounded_helper():
    assert bounded("a", 1, 0, 2) == 1
    for bad in (-1, 3, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            bounded("a", bad, 0, 2)


# 8. multi_panel の全体の予算
def test_multi_panel_total_values_budget(monkeypatch):
    monkeypatch.setattr(server, "MAX_TOTAL_VALUES", 100)
    panels = [{"tool": "cv_plot", "arguments": {"potential": list(range(30)), "current": list(range(30))}}] * 2
    _refuses(lambda: server.multi_panel_figure(panels=panels), "in total")
    assert server._count_numbers({"a": [[1, 2], [3.0]], "b": "x", "c": True}) == 3


# 9. ラベルの一覧
def test_labels_limit_is_max_points():
    from huitu_mcp.core import MAX_POINTS

    assert len(labels("g", ["a"] * MAX_POINTS)) == MAX_POINTS
    with pytest.raises(ValueError, match=str(MAX_POINTS)):
        labels("g", ["a"] * (MAX_POINTS + 1))


def test_heatmap_with_201_row_labels():
    server.heatmap_plot(values=np.ones((201, 2)).tolist(), row_labels=[f"r{i}" for i in range(201)])


def test_box_violin_long_form_with_many_labels():
    n = 20_000
    server.box_violin_plot(values=list(np.random.default_rng(0).random(n)), group_labels=["a", "b"] * (n // 2))


# 10. tafel
def test_tafel_fit_range_is_sorted_and_needs_two_points():
    kw = dict(log_j=[-3.0, -2.5, -2.0, -1.5], eta=[0.1, 0.15, 0.2, 0.25])
    server.tafel_plot(fit_range=[0.22, 0.12], **kw)
    _refuses(lambda: server.tafel_plot(fit_range=[0.5, 0.6], **kw), "fit_range")
    _refuses(lambda: server.tafel_plot(fit_range=[0.14, 0.16], **kw), "fit_range")


# 11. 説明
def test_docstrings_match_drawing():
    assert "filled curve with a solid line" in server.xps_plot.__doc__
    assert "dashed filled" not in server.xps_plot.__doc__
    assert "(count%)" in server.waffle_plot.__doc__ and "100" in server.waffle_plot.__doc__


# 12. xrd
def test_xrd_legend_and_hkl_stagger():
    kw = dict(two_theta=[10.0, 20, 30, 40], intensity=[1.0, 5, 2, 8], hkl_positions=[20.0, 30], hkl_labels=["(1)", "(2)"])
    server.xrd_plot(legend="none", hkl_stagger=False, **kw)
    server.xrd_plot(legend="best", more_series=[{"y": [2, 3, 1, 4], "label": "ref"}], label="s", **kw)


# 13. 長さ違いのエラー文
def test_nyquist_length_error_names_columns():
    with pytest.raises(ValueError, match=r"columns differ in length: \{'z_real': 2, 'minus_z_imag': 1\}"):
        server.nyquist_plot(z_real=[1.0, 2.0], minus_z_imag=[1.0])


# 14. 戻りの 1 行説明
def test_summary_line_matches_0_1():
    tt = np.linspace(10, 60, 300)
    r = server.rietveld_plot(two_theta=tt.tolist(), observed=np.sin(tt).tolist(), calculated=np.cos(tt).tolist(), journal="nature")
    assert r.content[0].text == "Rietveld plot, 300 points, style nature."
    p = [{"tool": "cv_plot", "arguments": {"potential": [0, 1, 2], "current": [0, 1, 0]}}]
    assert server.multi_panel_figure(panels=p, journal="nature").content[0].text == "Multi-panel figure, 1 panels, style nature."


# 15. 辞書で呼んだとき
def test_dicts_are_accepted_for_model_lists():
    e = np.linspace(-5, 5, 20).tolist()
    server.dos_plot(energy=e, total=[1.0] * 20, projections=[{"label": "d", "values": [0.5] * 20}])
    server.band_structure_plot(
        kpath=[0.0, 1.0, 2.0], bands=[[0.0, 1.0, 0.5]], kpoints=[{"label": "G", "position": 0.0}]
    )
    reg = [{"label": "A", "x": [0, 1, 1], "y": [0, 0, 1]}]
    server.phase_diagram_plot(regions=reg, invariants=[{"x": 0.5, "y": 0.5, "label": "e"}])
