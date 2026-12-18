"""電気化学の道具（CV・GCD・サイクル・Bode・Tafel・dQ/dV・Nyquist）を確かめる。"""

from __future__ import annotations

import base64

import huitu
import matplotlib.pyplot as plt
import numpy as np
import pytest

from huitu_mcp import server
from huitu_mcp.core import Series
from huitu_mcp.kinds.electrochem import DqdvCycle

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
STYLES = ["default", "nature"]


def _png(result) -> bytes:
    data = base64.b64decode(result.content[1].data)
    assert data.startswith(PNG_MAGIC)
    return data


def _cv(n=120, shift=0.0):
    v = np.concatenate([np.linspace(0, 1, n // 2), np.linspace(1, 0, n // 2)])
    return v.tolist(), (np.sin(6 * v + shift) * 0.5 + 0.1 * np.cos(v)).tolist()


def _gcd(n=100):
    q = np.linspace(0, 150, n)
    return q.tolist(), (3.0 - 1.2 * q / 150).tolist()


def _dqdv(n=200):
    v = np.linspace(2.5, 4.2, n)
    q = 150 / (1 + np.exp(-(v - 3.6) * 12))
    return v.tolist(), q.tolist()


def _bode(n=40):
    f = np.logspace(-1, 5, n)
    mag = 10 + 1000 / np.sqrt(1 + (f / 100) ** 2)
    phase = -np.degrees(np.arctan(f / 100))
    return f.tolist(), mag.tolist(), phase.tolist()


def _calls():
    """各道具の（道具名, 呼び出しの引数）。重ね・オプション付きのものも含む。"""
    v, i = _cv()
    _, i2 = _cv(shift=0.4)
    q, p = _gcd()
    dv, dq = _dqdv()
    f, mag, ph = _bode()
    cyc = list(range(1, 31))
    cap = [200 - c for c in cyc]
    zr = np.linspace(1, 50, 40)
    zi = np.sqrt(np.clip(25**2 - (zr - 25) ** 2, 0, None))
    return {
        "cv_plot": dict(potential=v, current=i),
        "gcd_plot": dict(capacity=q, potential=p),
        "cycle_plot": dict(cycle=cyc, capacity=cap, coulombic_efficiency=[99.0] * 30),
        "bode_plot": dict(frequency=f, magnitude=mag, phase=ph),
        "tafel_plot": dict(log_j=np.linspace(-6, -3, 30).tolist(), eta=np.linspace(0.05, 0.4, 30).tolist()),
        "dqdv_plot": dict(voltage=dv, capacity=dq),
        "nyquist_plot": dict(z_real=zr.tolist(), minus_z_imag=zi.tolist()),
    }


@pytest.mark.parametrize("journal", STYLES)
@pytest.mark.parametrize("name", list(_calls()))
def test_each_tool_draws_png(name, journal):
    result = getattr(server, name)(**_calls()[name], journal=journal)
    _png(result)


def test_cv_and_gcd_overlay_with_labels():
    v, i = _cv()
    _, i2 = _cv(shift=0.4)
    r = server.cv_plot(v, i, label="1 mV/s", more_series=[Series(y=i2, label="5 mV/s")])
    _png(r)
    q, p = _gcd()
    r = server.gcd_plot(q, p, label="0.1 C", more_series=[Series(x=q, y=[x - 0.1 for x in p], label="1 C")])
    _png(r)


def test_cycle_without_and_with_hidden_efficiency():
    cyc = list(range(1, 11))
    cap = [150.0 - c for c in cyc]
    _png(server.cycle_plot(cyc, cap))
    _png(server.cycle_plot(cyc, cap, coulombic_efficiency=[99.0] * 10, show_efficiency=False))


def test_bode_complex_input():
    f, mag, ph = _bode()
    zr = [m * np.cos(np.radians(p)) for m, p in zip(mag, ph)]
    zi = [m * np.sin(np.radians(p)) for m, p in zip(mag, ph)]
    _png(server.bode_plot(f, z_real=zr, z_imag=zi, input_format="complex"))


def test_tafel_fit_range_and_no_fit():
    c = _calls()["tafel_plot"]
    _png(server.tafel_plot(**c, fit_range=[0.1, 0.3], label="sample"))
    _png(server.tafel_plot(**c, fit=False))


def test_dqdv_options_and_charge_discharge_overlay():
    v, q = _dqdv()
    q2 = [x * 0.95 for x in q]
    r = server.dqdv_plot(
        v, q, discharge_capacity=q2, label="charge", discharge_label="discharge",
        more_cycles=[DqdvCycle(capacity=q2, label="cycle 2")],
        window=7, polyorder=2, xlabel="V", ylabel="dQ/dV", show_zero=False,
    )
    _png(r)
    _png(server.dqdv_plot(v, q, smooth="none"))


def test_nyquist_overlay_and_negate():
    c = _calls()["nyquist_plot"]
    neg = [-y for y in c["minus_z_imag"]]
    r = server.nyquist_plot(
        c["z_real"], neg, label="A", negate_imag=True, equal_aspect=False,
        more_series=[Series(x=c["z_real"], y=[-y for y in neg], label="B")],
    )
    _png(r)


@pytest.mark.parametrize("name", list(_calls()))
def test_panels(name):
    r = server.multi_panel_figure(
        [{"tool": name, "arguments": _calls()[name]}, {"tool": name, "arguments": _calls()[name]}],
        journal="nature",
    )
    _png(r)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        server.cv_plot([0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        server.cv_plot([], [])
    with pytest.raises(ValueError):
        server.cv_plot([0.0, 1.0], [1.0, 2.0], more_series=[Series(y=[1.0])])
    with pytest.raises(ValueError):
        server.gcd_plot([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        server.cycle_plot([1.0, 2.0], [1.0, 2.0], coulombic_efficiency=[99.0])
    with pytest.raises(ValueError):
        server.bode_plot([1.0, 10.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        server.bode_plot([0.0, 10.0], [1.0, 2.0], [1.0, 2.0])  # 周波数は正
    with pytest.raises(ValueError):
        server.bode_plot([1.0, 10.0], [1.0, 2.0], [1.0, 2.0], z_real=[1.0, 2.0])  # 形式違いの列
    with pytest.raises(ValueError):
        server.tafel_plot([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        server.tafel_plot([1.0, 2.0], [1.0, 2.0], fit_range=[0.1])
    with pytest.raises(ValueError):
        server.dqdv_plot([2.5, 3.0, 3.5], [1.0, 2.0])
    with pytest.raises(ValueError):
        server.dqdv_plot([2.5, 3.0, 3.5], [1.0, 2.0, 3.0], window=4)
    with pytest.raises(ValueError):
        server.nyquist_plot([1.0, 2.0], [])


def test_numpy_only_reaches_huitu(monkeypatch):
    """huitu のデータの引数には配列だけが届き、save は渡らない。"""
    seen = {}

    def spy(name):
        def fake(data, *args, **kwargs):
            seen[name] = (data, args, kwargs)
            fig, ax = plt.subplots()
            return fig, ax

        return fake

    for fn in ["plot_cv", "plot_gcd", "plot_cycle", "plot_bode", "plot_tafel", "plot_dqdv", "plot_eis"]:
        monkeypatch.setattr(huitu, fn, spy(fn))

    def arrays(data):
        if isinstance(data, np.ndarray):
            return True
        if isinstance(data, (tuple, list)):
            return all(arrays(d) for d in data)
        return False

    for name in _calls():
        getattr(server, name)(**_calls()[name])
    # ツール名 → huitu の関数名
    mapping = {
        "cv_plot": "plot_cv", "gcd_plot": "plot_gcd", "cycle_plot": "plot_cycle",
        "bode_plot": "plot_bode", "tafel_plot": "plot_tafel", "dqdv_plot": "plot_dqdv",
        "nyquist_plot": "plot_eis",
    }
    assert set(seen) == set(mapping.values())
    for fn, (data, args, kwargs) in seen.items():
        assert arrays(data), fn
        assert "save" not in kwargs, fn
        assert not any(isinstance(a, str) for a in args), fn

    # 重ねたときは、配列の一覧が届く
    v, i = _cv()
    server.cv_plot(v, i, more_series=[Series(y=i)])
    data, _, kwargs = seen["plot_cv"]
    assert isinstance(data, list) and len(data) == 2 and arrays(data)
    # 重ねる系列に 2 本だけでも一覧として扱われる（huitu の判定が単一と取り違えない）
    assert kwargs["labels"] is None
