"""道具の定義・画面・描画・入力の断り方を確かめる。"""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest

from huitu_mcp import server

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JOURNALS = ["default", "nature", "science", "acs", "rsc", "elsevier"]


def _rietveld_columns(n: int = 300):
    tt = np.linspace(10, 80, n)
    calc = 0.05 + np.exp(-((tt - 28.4) ** 2) / 0.1) + 0.6 * np.exp(-((tt - 47.3) ** 2) / 0.1)
    obs = calc + 0.01 * np.sin(tt * 7)
    return tt.tolist(), obs.tolist(), calc.tolist()


def _png(result) -> bytes:
    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1
    assert images[0].mimeType == "image/png"
    return base64.b64decode(images[0].data)


def test_every_huitu_plot_function_is_wrapped_or_listed_as_not_wrapped():
    """huitu の描画関数は、道具にするか、理由つきで NOT_WRAPPED に載せるかのどちらか。
    Dependabot が huitu を上げて関数が増えたら、ここで落ちて知らせる。"""
    import huitu

    plot_functions = {n for n in huitu.__all__ if n.startswith("plot_")}
    wrapped = {k.huitu for k in server._KINDS.values()}
    assert not (wrapped & set(server.NOT_WRAPPED))
    assert plot_functions - wrapped - set(server.NOT_WRAPPED) == set()
    assert wrapped <= plot_functions


def test_tools_declare_panel_and_read_only():
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in tools}
    # 既存の利用者が保存している道具の名前は残す
    assert {"rietveld_plot", "nyquist_plot", "multi_panel_figure"} <= names
    assert names == set(server._KINDS) | {"multi_panel_figure"}
    for t in tools:
        assert t.meta == {"ui": {"resourceUri": server.PANEL_URI}}
        assert t.annotations.readOnlyHint is True
        assert t.title and t.description
        # 和型（anyOf）にすると、ホストの入力欄が JSON を書く欄になる
        for name, prop in t.inputSchema["properties"].items():
            assert "anyOf" not in prop and "oneOf" not in prop, (t.name, name)


def test_existing_tools_keep_their_inputs():
    """0.1 で保存されたノートの引数が、そのまま通ること。"""
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    rv = tools["rietveld_plot"].inputSchema
    assert set(rv["required"]) == {"two_theta", "observed", "calculated"}
    assert {"background", "bragg_positions", "journal"} <= set(rv["properties"])
    ny = tools["nyquist_plot"].inputSchema
    assert set(ny["required"]) == {"z_real", "minus_z_imag"}
    for t in (rv, ny):
        for name in t["required"]:
            assert t["properties"][name]["type"] == "array"


def test_panel_resource_is_mcp_app_html():
    contents = asyncio.run(server.mcp.read_resource(server.PANEL_URI))
    first = list(contents)[0]
    assert first.mime_type == server.PANEL_MIME
    assert "ui/initialize" in first.content
    # 画面は外から何も読み込まない
    assert "http://" not in first.content and "https://" not in first.content


@pytest.mark.parametrize("journal", JOURNALS)
def test_rietveld_draws_png_in_every_style(journal):
    tt, obs, calc = _rietveld_columns()
    result = server.rietveld_plot(tt, obs, calc, bragg_positions=[28.4, 47.3], journal=journal)
    assert _png(result).startswith(PNG_MAGIC)
    assert result.content[0].type == "text"


def test_rietveld_with_background():
    tt, obs, calc = _rietveld_columns()
    result = server.rietveld_plot(tt, obs, calc, background=[0.05] * len(tt))
    assert _png(result).startswith(PNG_MAGIC)


def test_result_stays_small_enough_for_hosts():
    tt, obs, calc = _rietveld_columns(5000)
    result = server.rietveld_plot(tt, obs, calc)
    # ホスト（Graphium）は 512 KB を超える結果を残さない
    assert len(result.model_dump_json()) < 400_000


@pytest.mark.parametrize("journal", JOURNALS)
def test_nyquist_draws_png_in_every_style(journal):
    theta = np.linspace(0, np.pi, 60)
    zr = (10 + 50 * (1 + np.cos(theta))).tolist()
    zi = (50 * np.sin(theta)).tolist()
    assert _png(server.nyquist_plot(zr, zi, journal=journal)).startswith(PNG_MAGIC)


def test_rejects_columns_of_different_length():
    tt, obs, calc = _rietveld_columns()
    with pytest.raises(ValueError, match="differ in length"):
        server.rietveld_plot(tt, obs[:-1], calc)


def test_rejects_empty_and_non_finite_and_too_long():
    with pytest.raises(ValueError, match="empty"):
        server.nyquist_plot([], [])
    with pytest.raises(ValueError, match="finite"):
        server.nyquist_plot([1.0, float("nan")], [1.0, 2.0])
    too_many = [0.0] * (server.MAX_POINTS + 1)
    with pytest.raises(ValueError, match="limit"):
        server.nyquist_plot(too_many, too_many)


def test_figures_are_closed_after_drawing():
    import matplotlib.pyplot as plt

    tt, obs, calc = _rietveld_columns()
    server.rietveld_plot(tt, obs, calc)
    assert plt.get_fignums() == []


def test_style_does_not_depend_on_previous_call():
    theta = np.linspace(0, np.pi, 40)
    zr, zi = (10 + 50 * (1 + np.cos(theta))).tolist(), (50 * np.sin(theta)).tolist()
    first = _png(server.nyquist_plot(zr, zi, journal="default"))
    server.nyquist_plot(zr, zi, journal="nature")
    again = _png(server.nyquist_plot(zr, zi, journal="default"))
    assert first == again


def test_nothing_reaches_stdout_while_drawing(monkeypatch, capsys):
    """stdio の MCP では標準出力が通信路。huitu が print しても混ざらないこと。"""
    import huitu

    real = huitu.use_journal

    def noisy(name="default", **kw):
        print("huitu: Helvetica not found; falling back")
        return real(name, **kw)

    monkeypatch.setattr(huitu, "use_journal", noisy)
    server.nyquist_plot([10.0, 20.0, 30.0], [0.0, 5.0, 0.0])
    out = capsys.readouterr()
    assert out.out == ""
    assert "Helvetica" in out.err


def test_figures_are_closed_when_drawing_fails(monkeypatch):
    import huitu
    import matplotlib.pyplot as plt

    def broken(*a, **kw):
        plt.figure()
        raise RuntimeError("boom")

    monkeypatch.setattr(huitu, "plot_eis", broken)
    with pytest.raises(RuntimeError):
        server.nyquist_plot([1.0, 2.0], [1.0, 2.0])
    assert plt.get_fignums() == []


def test_rejects_values_too_large():
    with pytest.raises(ValueError, match="larger than"):
        server.nyquist_plot([0.0, 1.7e308], [0.0, 1.0])
    with pytest.raises(ValueError, match="larger than"):
        server.rietveld_plot([1.0, 2.0], [1e308, -1e308], [0.0, 0.0])


def test_optional_columns_are_checked_too():
    tt, obs, calc = _rietveld_columns(50)
    with pytest.raises(ValueError, match="differ in length"):
        server.rietveld_plot(tt, obs, calc, background=[0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        server.rietveld_plot(tt, obs, calc, bragg_positions=[float("inf")])


def _call(name: str, args: dict):
    return asyncio.run(server.mcp.call_tool(name, args))


@pytest.mark.parametrize(
    "args",
    [
        {"z_real": [1, 2], "minus_z_imag": [1, 2], "journal": "../../x"},
        {"z_real": "/etc/passwd", "minus_z_imag": [1, 2]},
        {"z_real": [1, None], "minus_z_imag": [1, 2]},
        {"z_real": [1, "a"], "minus_z_imag": [1, 2]},
    ],
)
def test_schema_rejects_paths_and_unknown_styles(args):
    """入口の検査。文字列やパスが huitu（ファイルを読む分岐を持つ）へ届かないこと。"""
    with pytest.raises(Exception):
        _call("nyquist_plot", args)


def test_huitu_only_receives_arrays(monkeypatch):
    import huitu

    seen = []
    real_eis, real_rv = huitu.plot_eis, huitu.plot_rietveld
    monkeypatch.setattr(huitu, "plot_eis", lambda data, **kw: (seen.append((data, kw)), real_eis(data, **kw))[1])
    monkeypatch.setattr(huitu, "plot_rietveld", lambda data, **kw: (seen.append((data, kw)), real_rv(data, **kw))[1])
    tt, obs, calc = _rietveld_columns(50)
    server.rietveld_plot(tt, obs, calc)
    server.nyquist_plot([1.0, 2.0, 3.0], [0.0, 1.0, 0.0])
    rv, eis = seen
    assert isinstance(rv[0], np.ndarray)
    assert isinstance(eis[0], tuple) and all(isinstance(a, np.ndarray) for a in eis[0])
    for _, kw in seen:
        assert kw.get("save") is None


def test_server_reports_its_own_version():
    # initialize で SDK の版ではなく huitu-mcp の版を名乗る
    from huitu_mcp import __version__

    assert server.mcp._mcp_server.version == __version__
