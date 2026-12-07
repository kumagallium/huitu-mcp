# huitu-mcp

An unofficial [MCP](https://modelcontextprotocol.io/) server that draws materials-science figures with
[huitu](https://github.com/yinliang420/Scientific_Illustration) and shows them in hosts that support
[MCP Apps](https://github.com/modelcontextprotocol/ext-apps).

You pass numeric columns. The server returns a PNG figure and a small panel that displays it.
All plotting is done by huitu. This project only wraps it. It is not affiliated with the huitu authors.

![A Rietveld refinement figure kept as a block in a Graphium note, drawn from the columns of the table above it](docs/graphium-note-block.png)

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
uvx --from git+https://github.com/kumagallium/huitu-mcp huitu-mcp
```

The first start downloads huitu and its dependencies (matplotlib, numpy, pandas, scipy and others), so it can
take a minute.

As an MCP server entry:

```json
{
  "mcpServers": {
    "huitu": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/kumagallium/huitu-mcp", "huitu-mcp"]
    }
  }
}
```

## What was checked

- With [Graphium](https://github.com/kumagallium/Graphium) (development build, in a browser): registered the
  server in settings, filled the tool's inputs from the columns of a table in a note, drew the figure, saved the
  note, and reopened it. The figure stayed as a block and the tool was not called again on reopen.
- The test suite draws both figures in all six style presets, on macOS and without LaTeX installed.

Not checked: other MCP Apps hosts, desktop builds, and calling the tools from a chat model.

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

huitu is pinned to a commit of its repository in `pyproject.toml`. To pick up a newer huitu, change the commit
and run the tests.

## Credits and license

Figures are drawn by [huitu](https://github.com/yinliang420/Scientific_Illustration) (MIT), by the huitu authors.
This wrapper is MIT licensed. See [LICENSE](LICENSE).
