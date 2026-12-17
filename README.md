# huitu-mcp

<!-- mcp-name: io.github.kumagallium/huitu-mcp -->

An unofficial [MCP](https://modelcontextprotocol.io/) server that draws materials-science figures with
[huitu](https://github.com/yinliang420/Scientific_Illustration) and shows them in hosts that support
[MCP Apps](https://github.com/modelcontextprotocol/ext-apps).

You pass numeric columns. The server returns a PNG figure and a small panel that displays it.
All plotting is done by huitu. This project only wraps it. It is not affiliated with the huitu authors.

It works in any host that supports MCP Apps. Hosts it has been checked in are listed under
[Where it was checked](#where-it-was-checked).

| Claude Desktop (chat) | Graphium (a note) |
|---|---|
| ![The rietveld_plot panel shown in a Claude Desktop chat, drawn from made-up example data](https://raw.githubusercontent.com/kumagallium/huitu-mcp/main/docs/claude-desktop-panel.png) | ![A Rietveld refinement figure kept as a block in a Graphium note, drawn from the columns of the table above it](https://raw.githubusercontent.com/kumagallium/huitu-mcp/main/docs/graphium-note-block.png) |

## Tools

| Tool | Draws | Columns |
|---|---|---|
| `rietveld_plot` | Observed points, calculated line, optional background and Bragg ticks, difference curve in a lower panel | `two_theta`, `observed`, `calculated` (required), `background`, `bragg_positions` (optional) |
| `nyquist_plot` | Z′ against −Z″ with equal axis scaling | `z_real`, `minus_z_imag` (required) |

Both tools take `journal`, one of huitu's style presets: `default`, `nature`, `science`, `acs`, `rsc`, `elsevier`.

Both tools are declared read-only. The figure is built in memory and returned; the server does not save it
anywhere. (matplotlib keeps its own font cache in your home directory.)

## Run

You need [uv](https://docs.astral.sh/uv/). Python 3.10 or later is fetched by uv if you do not have it.

```bash
uvx huitu-mcp
```

The first start downloads huitu and its dependencies (matplotlib, numpy, pandas, scipy and others), so it can
take a minute.


The package is on [PyPI](https://pypi.org/project/huitu-mcp/) and listed in the official
[MCP Registry](https://registry.modelcontextprotocol.io/) as `io.github.kumagallium/huitu-mcp`. Hosts that search
the registry can install it from there.

As an MCP server entry:

```json
{
  "mcpServers": {
    "huitu": {
      "command": "uvx",
      "args": ["huitu-mcp"]
    }
  }
}
```

## Where it was checked

| Host | Version | What was checked |
|---|---|---|
| Claude Desktop (macOS) | 19.9903.1, huitu-mcp 0.1.0 from PyPI | Added the server entry above, asked in a chat to draw made-up example data with `rietveld_plot`. The figure was shown in the tool's panel. |
| [Graphium](https://github.com/kumagallium/Graphium) | development build, in a browser | Registered the server in settings, filled the tool's inputs from the columns of a table in a note, drew the figure, saved the note, and reopened it. The figure stayed as a block and the tool was not called again on reopen. Graphium also finds the server by searching "huitu" in its MCP Registry search. |

The test suite draws both figures in all six style presets, on macOS and without LaTeX installed.

Not checked: other MCP Apps hosts (including ChatGPT) and Windows.

When a chat model fills the columns, it copies the numbers into the tool call itself. Check that the plotted
data matches your file.

## Limits

- A column can hold up to 20,000 values. Thin out longer columns before passing them.
- `nyquist_plot` expects −Z″. If your file holds raw Z″, flip its sign first.
- The figure is a PNG at 200 dpi. There is no vector output yet.
- The panel only displays the returned image. It has no controls.
- Hosts without MCP Apps support still receive the PNG as a normal image result.

## Develop

```bash
uv run --extra dev pytest -q
```

huitu is pinned to an exact PyPI release in `pyproject.toml`. Dependabot opens a pull request when a new
huitu is released, and the tests run on it.

To release: set the same version in `pyproject.toml`, `src/huitu_mcp/__init__.py` and both places in
`server.json`, merge, then push a `v<version>` tag. The publish workflow checks that the versions match, runs
the tests, publishes to PyPI and then updates the MCP Registry entry.

## Credits and license

Figures are drawn by [huitu](https://github.com/yinliang420/Scientific_Illustration) (MIT), by the huitu authors.
This wrapper is MIT licensed. See [LICENSE](https://github.com/kumagallium/huitu-mcp/blob/main/LICENSE).
