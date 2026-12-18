"""x・y が大きい順でも、operando の図が行・列と目盛りを取り違えないこと。

huitu の operando 系は imshow で、軸の範囲を [最小, 最大] にとり 1 行目を y の最小に置く。
大きい順（例: 0, -0.3, -0.6 V）のまま渡すと、行と目盛りが食い違った図になっていた。
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from huitu_mcp import server

X = np.linspace(100, 800, 30)
Y_DESC = [0.0, -0.3, -0.6]
ROWS = [np.exp(-((X - 218) ** 2) / 200) * a for a in (1.0, 0.4, 0.08)]


def _png(result) -> bytes:
    return base64.b64decode(result.content[1].data)


def _flip(rows):
    return [r.tolist() for r in rows[::-1]]


def test_operando_map_same_figure_for_descending_and_ascending_y():
    desc = server.operando_map_plot(data=[r.tolist() for r in ROWS], x=X.tolist(), y=Y_DESC)
    asc = server.operando_map_plot(data=_flip(ROWS), x=X.tolist(), y=Y_DESC[::-1])
    assert _png(desc) == _png(asc)


def test_operando_map_same_figure_for_descending_x():
    rows = [r.tolist() for r in ROWS]
    rev = [r[::-1].tolist() for r in ROWS]
    a = server.operando_map_plot(data=rows, x=X.tolist(), y=[0.0, 1.0, 2.0])
    b = server.operando_map_plot(data=rev, x=X[::-1].tolist(), y=[0.0, 1.0, 2.0])
    assert _png(a) == _png(b)


def test_operando_echem_reorders_the_profile_with_the_rows():
    echem = [3.0, 3.5, 4.0]
    desc = server.operando_echem_plot(data=[r.tolist() for r in ROWS], x=X.tolist(), y=Y_DESC, echem=echem)
    asc = server.operando_echem_plot(data=_flip(ROWS), x=X.tolist(), y=Y_DESC[::-1], echem=echem[::-1])
    assert _png(desc) == _png(asc)


@pytest.mark.parametrize("ref_index_desc, ref_index_asc", [(0, 2), (1, 1), (2, 0)])
def test_operando_diffmap_keeps_the_same_reference_row(ref_index_desc, ref_index_asc):
    desc = server.operando_diffmap_plot(
        data=[r.tolist() for r in ROWS], x=X.tolist(), y=Y_DESC, reference_index=ref_index_desc
    )
    asc = server.operando_diffmap_plot(
        data=_flip(ROWS), x=X.tolist(), y=Y_DESC[::-1], reference_index=ref_index_asc
    )
    assert _png(desc) == _png(asc)


def test_operando_diffmap_reorders_the_reference_spectrum_with_x():
    ref = ROWS[1]
    rows = [r.tolist() for r in ROWS]
    rev = [r[::-1].tolist() for r in ROWS]
    a = server.operando_diffmap_plot(data=rows, x=X.tolist(), y=[0.0, 1.0, 2.0], reference_spectrum=ref.tolist())
    b = server.operando_diffmap_plot(
        data=rev, x=X[::-1].tolist(), y=[0.0, 1.0, 2.0], reference_spectrum=ref[::-1].tolist()
    )
    assert _png(a) == _png(b)


def test_huitu_receives_ascending_axes(monkeypatch):
    import huitu

    seen = {}
    real = huitu.plot_operando

    def spy(z, x=None, y=None, **kw):
        seen.update(z=z, x=x, y=y)
        return real(z, x=x, y=y, **kw)

    monkeypatch.setattr(huitu, "plot_operando", spy)
    server.operando_map_plot(data=[r.tolist() for r in ROWS], x=X.tolist(), y=Y_DESC)
    assert list(seen["y"]) == sorted(Y_DESC)
    # y の最小（-0.6 V）に置かれる 1 行目は、-0.6 V の行（いちばん弱い）
    assert np.allclose(seen["z"][0], ROWS[2])
