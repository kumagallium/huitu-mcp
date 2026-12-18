"""huitu の図を、MCP Apps の画面つきの道具として出す MCP サーバー（stdio）。

- huitu の描画関数 1 つにつき道具を 1 つ出す（kinds/ に分野ごとに置く）
- それとは別に、いくつかの図を 1 枚に並べる multi_panel_figure を出す
- 描画は huitu の関数をそのまま呼ぶ。こちらでは描き方を持たない
- 道具は 1 行の説明と PNG の画像を返す。図はメモリの上で作り、利用者のファイルには書かない
- 画面（ui://）は、返ってきた画像を見せるだけ
"""

from __future__ import annotations

import base64
import contextlib
import inspect
import io
import math
import sys
import threading
import typing
from importlib import resources
from typing import Any, Callable, Literal

import matplotlib

matplotlib.use("Agg")  # 画面の無い場所で描く

import matplotlib.pyplot as plt  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.types import CallToolResult, ImageContent, TextContent  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, validate_call  # noqa: E402

from huitu_mcp import __version__  # noqa: E402
from huitu_mcp.core import MAX_POINTS, Journal, Kind  # noqa: E402,F401 — MAX_POINTS はテストが読む
from huitu_mcp.kinds import ALL_KINDS  # noqa: E402

PANEL_URI = "ui://huitu-mcp/figure.html"
PANEL_MIME = "text/html;profile=mcp-app"

# 画像の解像度。MCP Apps のホストは結果の大きさに上限を持つことがあるので、控えめにする
PNG_DPI = 200
# 1 枚に並べる図の数の上限
MAX_PANELS = 12
# 保存する画像の 1 辺の上限（ピクセル）。huitu の様式は bbox: tight なので、軸の外の文字や点で
# 画像がいくらでも大きくなる
MAX_PIXELS = 12_000
# multi_panel_figure で、全パネルの arguments に含まれる数の個数の合計の上限
MAX_TOTAL_VALUES = 400_000

_UI_META = {"ui": {"resourceUri": PANEL_URI}}
# 読むだけ・外の世界に触れない道具だと宣言する（ホストが毎回の確認を省ける）
_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}

# matplotlib の pyplot と rcParams はプロセスで 1 つしかない。今の FastMCP は同期の道具を
# 1 件ずつ順に動かすので取り合いは起きないが、別スレッドで動かす版に備えて鍵をかけておく
_draw_lock = threading.Lock()

# huitu の関数のうち、道具にしていないものと、その理由。
# 新しい版の huitu が関数を足したら、テストが「どちらにも無い」と知らせる
NOT_WRAPPED = {
    "plot_crystal_vesta": "Starts the external VESTA program named by an environment variable. "
    "crystal_structure_plot covers the same figure through ASE.",
}

mcp = FastMCP(
    "huitu-mcp",
    instructions=(
        "Draws materials-science figures from numeric columns with the huitu plotting library. "
        "There is one tool per huitu plot function, plus multi_panel_figure to arrange several "
        "of them in one figure. Each tool returns a PNG image built in memory."
    ),
)
# FastMCP は版を受け取らないので、initialize で SDK の版ではなく自分の版を名乗るよう入れておく
mcp._mcp_server.version = __version__


@mcp.resource(PANEL_URI, mime_type=PANEL_MIME)
def figure_panel() -> str:
    """Panel that shows the figure returned by a tool."""
    return resources.files("huitu_mcp").joinpath("panel.html").read_text(encoding="utf-8")


def _count_numbers(value: Any) -> int:
    """入れ子の list・dict に含まれる数（真偽値を除く）の個数。"""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, dict):
        return sum(_count_numbers(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_count_numbers(v) for v in value)
    if isinstance(value, BaseModel):
        return _count_numbers(value.model_dump())
    return 0


def _check_output_size(fig) -> None:
    """保存される画像の大きさを、保存の前に求める。大きすぎるものは断る。"""
    if plt.rcParams["savefig.bbox"] == "tight":
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        pad = plt.rcParams["savefig.pad_inches"]
        w_in, h_in = bbox.width + 2 * pad, bbox.height + 2 * pad
    else:
        w_in, h_in = fig.get_size_inches()
    if not (math.isfinite(w_in) and math.isfinite(h_in)):
        raise ValueError("figure size could not be determined; a label or point may be at a non-finite position")
    w_px, h_px = w_in * PNG_DPI, h_in * PNG_DPI
    if w_px > MAX_PIXELS or h_px > MAX_PIXELS:
        raise ValueError(
            f"figure would be {w_px:.0f}x{h_px:.0f} px; the limit is {MAX_PIXELS} px on each side. "
            "A label or point lies far outside the axes."
        )


def _render(journal: str, plot: Callable[[], object], summary: str) -> CallToolResult:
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
            _check_output_size(fig)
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


def _make_tool(kind: Kind) -> Callable[..., CallToolResult]:
    """Kind の build() の引数に journal を足した関数を作る。FastMCP はこの形から入力の型を作る。"""
    hints = typing.get_type_hints(kind.build)
    params = [
        p.replace(annotation=hints[p.name]) for p in inspect.signature(kind.build).parameters.values()
    ]
    params.append(
        inspect.Parameter(
            "journal", inspect.Parameter.POSITIONAL_OR_KEYWORD, default="default", annotation=Journal
        )
    )
    signature = inspect.Signature(params, return_annotation=CallToolResult)

    def tool(*args: Any, **kwargs: Any) -> CallToolResult:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        journal = arguments.pop("journal")
        plan = kind.build(**arguments)
        return _render(journal, lambda: plan.plot(None, journal), f"{plan.summary.rstrip('.')}, style {journal}.")

    tool.__signature__ = signature  # type: ignore[attr-defined]
    tool.__annotations__ = {p.name: p.annotation for p in params} | {"return": CallToolResult}
    tool.__name__ = kind.name
    tool.__doc__ = inspect.getdoc(kind.build)
    return tool


_KINDS: dict[str, Kind] = {}
for _kind in ALL_KINDS:
    if _kind.name in _KINDS:
        raise RuntimeError(f"duplicate tool name {_kind.name}")
    _KINDS[_kind.name] = _kind
    _fn = _make_tool(_kind)
    mcp.add_tool(
        _fn,
        name=_kind.name,
        title=_kind.title,
        description=_fn.__doc__,
        annotations=_READ_ONLY,
        meta=_UI_META,
    )
    # テストや Python から server.xrd_plot(...) のように呼べるようにする
    globals()[_kind.name] = _fn

PanelTool = Literal[tuple(sorted(k.name for k in ALL_KINDS if k.panel))]  # type: ignore[valid-type]


class Panel(BaseModel):
    """One panel: a plot tool of this server and its arguments (without journal)."""

    model_config = ConfigDict(extra="forbid")

    tool: PanelTool = Field(description="Name of one of this server's plot tools.")  # type: ignore[valid-type]
    arguments: dict[str, Any] = Field(
        default={}, description="Arguments for that tool, as you would pass them to it, without journal."
    )


@mcp.tool(title="Multi-panel figure", annotations=_READ_ONLY, meta=_UI_META)
def multi_panel_figure(
    panels: list[Panel],
    columns: int = 2,
    panel_labels: Literal["(a)", "a", "A", "none"] = "a",
    journal: Journal = "default",
) -> CallToolResult:
    """Arrange several plots in one figure, in reading order, with panel letters.

    Each panel names one of this server's plot tools and the arguments for it (without journal).
    The whole figure uses one journal style. Plots that build their own multi-axis layout
    (Rietveld, BET, operando with an electrochemistry side panel, 3-D surface, crystal structure),
    the radar chart (it needs a polar axis) and the density plot with marginal=true
    cannot be a panel. columns is 1 to 4. Returns a PNG image.
    """
    import huitu

    panels = [Panel.model_validate(p) for p in panels]  # Python から辞書で呼ばれたとき
    if not panels:
        raise ValueError("panels is empty")
    if len(panels) > MAX_PANELS:
        raise ValueError(f"panels has {len(panels)} entries; the limit is {MAX_PANELS}")
    if not 1 <= columns <= 4:
        raise ValueError("columns must be 1 to 4")
    # 全パネルの数の個数の合計に上限を置く（build の前。1 つ 1 つは上限内でも、束ねると重くなる）
    total = sum(_count_numbers(p.arguments) for p in panels)
    if total > MAX_TOTAL_VALUES:
        raise ValueError(f"panels hold {total} numbers in total; the limit is {MAX_TOTAL_VALUES}")
    # 各パネルの引数は、単独の道具と同じ型で検査する
    plans = []
    for i, p in enumerate(panels):
        build = validate_call(_KINDS[p.tool].build)
        try:
            plans.append(build(**p.arguments))
        except Exception as e:  # どのパネルで断ったかを添える
            raise ValueError(f"panels[{i}] ({p.tool}): {e}") from e
    ncols = min(columns, len(plans))
    nrows = math.ceil(len(plans) / ncols)

    def plot():
        huitu.use_journal(journal)
        w, h = plt.rcParams["figure.figsize"]
        fig, axes = huitu.make_subplots(
            nrows,
            ncols,
            journal=journal,
            panel_labels=panel_labels != "none",
            label_style={"(a)": "({letter})", "a": "{letter}", "A": "{letter}"}.get(panel_labels, "{letter}"),
            figsize=(w * ncols, h * nrows),
            squeeze=False,
        )
        flat = list(axes.flat)
        if panel_labels == "A":
            for ax in flat:
                for t in ax.texts:
                    t.set_text(t.get_text().upper())
        for ax, plan in zip(flat, plans):
            plan.plot(ax, journal)
        for ax in flat[len(plans):]:
            ax.set_visible(False)
        # 様式が配置の仕組み（constrained layout など）を入れているときは、それに任せる。
        # tight_layout を重ねると、色の帯（colorbar）を持つ図で RuntimeError になる
        if fig.get_layout_engine() is None:
            fig.tight_layout()
        return fig

    return _render(journal, plot, f"Multi-panel figure, {len(plans)} panels, style {journal}.")


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
