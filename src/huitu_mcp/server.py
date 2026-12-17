"""huitu の図を、MCP Apps の画面つきの道具として出す MCP サーバー（stdio）。

- 描画は huitu の関数をそのまま呼ぶ。こちらでは描き方を持たない
- 道具は 1 行の説明と PNG の画像を返す。図はメモリの上で作り、利用者のファイルには書かない
- 画面（ui://）は、返ってきた画像を見せるだけ
"""

from __future__ import annotations

import base64
import contextlib
import io
import sys
import threading
from typing import Callable
from importlib import resources
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # 画面の無い場所で描く

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402

from huitu_mcp import __version__  # noqa: E402
from mcp.types import CallToolResult, ImageContent, TextContent  # noqa: E402

PANEL_URI = "ui://huitu-mcp/figure.html"
PANEL_MIME = "text/html;profile=mcp-app"

# 1 列あたりの上限。これより多い列は、間引いてから渡してもらう
MAX_POINTS = 20_000
# 値の大きさの上限。これを超える値は、描画の途中で桁あふれを起こす
MAX_ABS = 1e30
# 画像の解像度。MCP Apps のホストは結果の大きさに上限を持つことがあるので、控えめにする
PNG_DPI = 200

Journal = Literal["default", "nature", "science", "acs", "rsc", "elsevier"]

_UI_META = {"ui": {"resourceUri": PANEL_URI}}
# 読むだけ・外の世界に触れない道具だと宣言する（ホストが毎回の確認を省ける）
_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}

# matplotlib の pyplot と rcParams はプロセスで 1 つしかない。今の FastMCP は同期の道具を
# 1 件ずつ順に動かすので取り合いは起きないが、別スレッドで動かす版に備えて鍵をかけておく
_draw_lock = threading.Lock()

mcp = FastMCP(
    "huitu-mcp",
    instructions=(
        "Draws materials-science figures from numeric columns with the huitu plotting library. "
        "Each tool returns a PNG image built in memory."
    ),
)
# FastMCP は版を受け取らないので、initialize で SDK の版ではなく自分の版を名乗るよう入れておく
mcp._mcp_server.version = __version__


@mcp.resource(PANEL_URI, mime_type=PANEL_MIME)
def figure_panel() -> str:
    """Panel that shows the figure returned by a tool."""
    return resources.files("huitu_mcp").joinpath("panel.html").read_text(encoding="utf-8")


def _column(name: str, values: list[float]) -> np.ndarray:
    """1 列を数の配列にする。空・多すぎ・数でない値は、列の名前を添えて断る。"""
    if len(values) > MAX_POINTS:
        raise ValueError(f"{name} has {len(values)} points; the limit is {MAX_POINTS}")
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains a value that is not a finite number")
    if np.any(np.abs(arr) > MAX_ABS):
        raise ValueError(f"{name} contains a value larger than {MAX_ABS:g} in magnitude")
    return arr


def _same_length(**cols: np.ndarray) -> None:
    sizes = {k: int(v.size) for k, v in cols.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"columns differ in length: {sizes}")


def _draw(journal: str, plot: Callable[[], object], summary: str) -> CallToolResult:
    """様式を当ててから plot() を呼び、できた図を PNG にして返す。

    - 様式は毎回当て直す（huitu は、前の呼び出しの様式が残っていると default を当て直さない）
    - huitu は書体が見つからないときに標準出力へ知らせを出す。stdio の MCP では標準出力が
      通信路なので、描画の間は標準エラーへ回す
    - 成功しても失敗しても、作った図はすべて閉じる
    """
    import huitu

    with _draw_lock, contextlib.redirect_stdout(sys.stderr):
        try:
            huitu.use_journal(journal)
            fig = plot()
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=PNG_DPI)
        finally:
            plt.close("all")
    data = base64.b64encode(png.getvalue()).decode("ascii")
    return CallToolResult(
        content=[
            TextContent(type="text", text=summary),
            ImageContent(type="image", mimeType="image/png", data=data),
        ]
    )


@mcp.tool(title="Rietveld refinement plot", annotations=_READ_ONLY, meta=_UI_META)
def rietveld_plot(
    two_theta: list[float],
    observed: list[float],
    calculated: list[float],
    background: list[float] = [],  # noqa: B006 — 空の一覧を既定にすると、ホストの入力欄が「1 行 1 値」になる
    bragg_positions: list[float] = [],  # noqa: B006
    journal: Journal = "default",
) -> CallToolResult:
    """Draw a Rietveld refinement figure: observed points, calculated line, optional background,
    optional Bragg tick marks, and the difference curve in a lower panel.

    two_theta, observed and calculated are required and must have the same length.
    background, if given, must have that length too. bragg_positions are 2-theta values.
    Values must be finite. journal picks a style preset. Returns a PNG image.
    """
    import huitu

    tt = _column("two_theta", two_theta)
    obs = _column("observed", observed)
    calc = _column("calculated", calculated)
    _same_length(two_theta=tt, observed=obs, calculated=calc)
    cols = [tt, obs, calc]
    if background:
        bkg = _column("background", background)
        _same_length(two_theta=tt, background=bkg)
        cols.append(bkg)
    hkl = _column("bragg_positions", bragg_positions).tolist() if bragg_positions else None

    def plot():
        # huitu には配列だけを渡す（文字列やパスを渡すと、huitu はファイルを読みに行く）
        fig, _ = huitu.plot_rietveld(
            np.column_stack(cols),
            journal=journal,
            hkl_positions=hkl,
            bragg_label="Bragg" if hkl else "",
        )
        return fig

    return _draw(journal, plot, f"Rietveld plot, {tt.size} points, style {journal}.")


@mcp.tool(title="Nyquist plot (EIS)", annotations=_READ_ONLY, meta=_UI_META)
def nyquist_plot(
    z_real: list[float],
    minus_z_imag: list[float],
    journal: Journal = "default",
) -> CallToolResult:
    """Draw a Nyquist plot (Z' against -Z'') with equal axis scaling.

    z_real and minus_z_imag are required and must have the same length. minus_z_imag must already
    be -Z'' (positive for a capacitive response). If your file holds raw Z'', flip its sign first.
    journal picks a style preset. Returns a PNG image.
    """
    import huitu

    zr = _column("z_real", z_real)
    zi = _column("minus_z_imag", minus_z_imag)
    _same_length(z_real=zr, minus_z_imag=zi)

    def plot():
        fig, _ = huitu.plot_eis((zr, zi), journal=journal)
        return fig

    return _draw(journal, plot, f"Nyquist plot, {zr.size} points, style {journal}.")


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
