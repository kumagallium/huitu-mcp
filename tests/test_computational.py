"""計算科学の道具（バンド・DOS・COHP・Pourbaix・状態図・結晶構造）を確かめる。"""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path

import huitu
import matplotlib.pyplot as plt
import numpy as np
import pytest

from huitu_mcp import server
from huitu_mcp.kinds import computational
from huitu_mcp.kinds.computational import Invariant, KPoint, Projection, Region

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
STYLES = ["default", "nature"]

CIF = """data_NaCl
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 Na 0.0 0.0 0.0
Cl1 Cl 0.5 0.5 0.5
"""


def _png(result) -> bytes:
    data = base64.b64decode(result.content[1].data)
    assert data.startswith(PNG_MAGIC)
    return data


def _energy(n=80):
    return np.linspace(-6, 6, n)


def _regions():
    return [
        Region(label="Fe2+", x=[0, 6, 6, 0], y=[-1, -1, 0, 0]),
        Region(label="Fe2O3", x=[6, 14, 14, 6], y=[-1, -1, 1, 1], color="tab:orange"),
    ]


def _calls():
    e = _energy()
    t = np.exp(-(e**2) / 4)
    k = np.linspace(0, 3, 50)
    return {
        "band_structure_plot": dict(
            kpath=k.tolist(), bands=[(np.cos(k + s) * 2).tolist() for s in (0, 1, 2)]
        ),
        "dos_plot": dict(energy=e.tolist(), total=t.tolist()),
        "cohp_plot": dict(energy=e.tolist(), cohp=(np.sin(e) * t).tolist()),
        "pourbaix_plot": dict(regions=_regions()),
        "phase_diagram_plot": dict(regions=_regions()),
    }


@pytest.mark.parametrize("journal", STYLES)
@pytest.mark.parametrize("name", list(_calls()))
def test_each_tool_draws_png(name, journal):
    _png(getattr(server, name)(**_calls()[name], journal=journal))


def test_band_with_ticks_kpoints_and_range():
    c = _calls()["band_structure_plot"]
    k = c["kpath"]
    _png(server.band_structure_plot(**c, k_labels=["G", "X", "M"], k_ticks=[k[0], k[25], k[-1]], y_range=[-3, 3], color="tab:blue", linewidth=1.0))
    _png(server.band_structure_plot(**c, kpoints=[KPoint(label="G", position=k[0]), KPoint(label="X", position=k[-1])]))


def test_dos_projections_vertical():
    c = _calls()["dos_plot"]
    proj = [Projection(label="Fe-d", values=c["total"]), Projection(label="O-p", values=c["total"])]
    _png(server.dos_plot(**c, projections=proj, orientation="vertical", fill_total=False))


def test_cohp_icohp_and_projections():
    c = _calls()["cohp_plot"]
    ic = np.cumsum(c["cohp"]).tolist()
    r = server.cohp_plot(**c, icohp=ic, show_icohp=True, projections=[Projection(label="Fe-O", values=c["cohp"])], bonding_color="green", antibonding_color="#aa0000", line_color="k")
    _png(r)


def test_pourbaix_and_phase_options():
    _png(server.pourbaix_plot(_regions(), ph_range=[0, 14], e_range=[-1.5, 2.0], water_stability=False, alpha=0.6, edge_color="grey"))
    _png(
        server.phase_diagram_plot(
            _regions(), xlabel="x (at%)", ylabel="T (K)", alpha=0.3,
            invariants=[Invariant(x=7, y=0, label="eutectic")],
        )
    )


@pytest.mark.parametrize("name", [n for n in _calls()])
def test_panels(name):
    r = server.multi_panel_figure(
        [{"tool": name, "arguments": _calls()[name]}, {"tool": name, "arguments": _calls()[name]}],
        journal="nature",
    )
    _png(r)


def test_crystal_cannot_be_a_panel():
    assert "crystal_structure_plot" not in server.PanelTool.__args__


def test_rejects_bad_input():
    c = _calls()
    with pytest.raises(ValueError):
        server.band_structure_plot([0.0, 1.0], [[1.0]])  # 長さ違い
    with pytest.raises(ValueError):
        server.band_structure_plot([], [[1.0]])
    with pytest.raises(ValueError):
        server.band_structure_plot([0.0, 1.0], [])
    with pytest.raises(ValueError):
        server.band_structure_plot(**c["band_structure_plot"], k_labels=["G"])  # 片方だけ
    with pytest.raises(ValueError):
        server.band_structure_plot(**c["band_structure_plot"], color="not-a-color")
    with pytest.raises(ValueError):
        server.dos_plot([0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        server.dos_plot([], [])
    with pytest.raises(ValueError):
        server.dos_plot(**c["dos_plot"], projections=[Projection(label="a", values=[1.0])])
    with pytest.raises(ValueError):
        server.cohp_plot([0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        server.cohp_plot(**c["cohp_plot"], show_icohp=True)  # icohp が無い
    with pytest.raises(ValueError):
        server.pourbaix_plot([])
    with pytest.raises(ValueError):
        server.pourbaix_plot([Region(label="a", x=[0, 1, 2], y=[0, 1])])
    with pytest.raises(ValueError):
        server.pourbaix_plot([Region(label="a", x=[0, 1], y=[0, 1])])  # 頂点が 2 つ
    with pytest.raises(ValueError):
        server.pourbaix_plot([Region(label="a", x=[0, 1, 2], y=[0, 1, 0], color="nope")])
    with pytest.raises(ValueError):
        server.pourbaix_plot(_regions(), alpha=2.0)
    with pytest.raises(ValueError):
        server.phase_diagram_plot(_regions(), edge_color="nope")


def test_numpy_only_reaches_huitu(monkeypatch):
    seen = {}

    def spy(name):
        def fake(data, *args, **kwargs):
            seen[name] = (data, args, kwargs)
            fig, ax = plt.subplots()
            return fig, ax

        return fake

    mapping = {
        "band_structure_plot": "plot_band", "dos_plot": "plot_dos", "cohp_plot": "plot_cohp",
        "pourbaix_plot": "plot_pourbaix", "phase_diagram_plot": "plot_phase_diagram",
    }
    for fn in mapping.values():
        monkeypatch.setattr(huitu, fn, spy(fn))

    def arrays(data):
        if isinstance(data, np.ndarray):
            return True
        if isinstance(data, (tuple, list)):
            return all(arrays(d) for d in data)
        return False

    calls = _calls() | {
        "dos_plot": _calls()["dos_plot"] | {"projections": [Projection(label="p", values=_calls()["dos_plot"]["total"])]},
    }
    for name, args in calls.items():
        getattr(server, name)(**args)
    for fn, (data, a, kwargs) in seen.items():
        assert "save" not in kwargs, fn
        assert not any(isinstance(x, str) for x in a), fn
        if fn in ("plot_pourbaix", "plot_phase_diagram"):
            assert all(isinstance(r["vertices"], np.ndarray) for r in data), fn
        else:
            assert arrays(data), fn
    # 投影の値も配列
    assert all(isinstance(v, np.ndarray) for v in seen["plot_dos"][2]["projections"].values())


# ---------- 結晶構造 ----------


def test_crystal_passes_a_temporary_path_not_the_text(monkeypatch):
    monkeypatch.setattr(computational, "_require_ase", lambda: None)
    seen = {}

    def fake(cif_path, **kwargs):
        p = Path(cif_path)
        seen["path"] = p
        seen["text"] = p.read_text()  # 描く間は存在する
        seen["kwargs"] = kwargs
        fig, _ = plt.subplots(1, 3)
        return fig, None

    monkeypatch.setattr(huitu, "plot_crystal_ase", fake)
    _png(server.crystal_structure_plot(CIF, radii=0.6, rotation="10x,20y", scale=1.5, figsize=[5, 2]))
    assert seen["text"] == CIF
    assert not seen["path"].exists()  # 描いたあとは消える
    assert "save" not in seen["kwargs"]
    assert seen["kwargs"]["radii"] == 0.6 and seen["kwargs"]["figsize"] == (5.0, 2.0)


def test_crystal_rejects_bad_input(monkeypatch):
    monkeypatch.setattr(computational, "_require_ase", lambda: None)
    with pytest.raises(ValueError):
        server.crystal_structure_plot("")
    with pytest.raises(ValueError):
        server.crystal_structure_plot("not a cif")
    with pytest.raises(ValueError):
        server.crystal_structure_plot("data_x\n" + "a" * 1_000_001)
    with pytest.raises(ValueError):
        server.crystal_structure_plot(CIF, rotation="__import__('os')")
    with pytest.raises(ValueError):
        server.crystal_structure_plot(CIF, radii=0)
    with pytest.raises(ValueError):
        server.crystal_structure_plot(CIF, figsize=[5])


def test_crystal_says_so_when_ase_is_missing(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    with pytest.raises(ValueError, match="ASE"):
        server.crystal_structure_plot(CIF)


def test_crystal_draws_with_real_ase():
    pytest.importorskip("ase")
    _png(server.crystal_structure_plot(CIF))
    _png(server.crystal_structure_plot(CIF, journal="nature", rotation="10x,20y"))
    with pytest.raises(ValueError):
        server.crystal_structure_plot("data_broken\n_cell_length_a x\n")
