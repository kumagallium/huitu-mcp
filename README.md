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

There is one tool for each plot function that huitu 0.6.4 exports, plus `multi_panel_figure`, which arranges
several of them in one figure with panel letters. Each tool's arguments follow the huitu function it wraps:
numeric columns instead of files or DataFrames, and huitu's own defaults. The description of each tool lists
its columns. Extra matplotlib styling that huitu only passes through (`**kwargs`, and per-line colors such as
`rietveld_plot`'s `obs_color`) is not exposed.

Every tool takes `journal`, one of huitu's style presets: `default`, `nature`, `science`, `acs`, `rsc`,
`elsevier`. All tools are declared read-only. The figure is built in memory and returned; the server does not
save it. The one file it writes is for `crystal_structure_plot`: the CIF text goes to a temporary directory so
ASE can read it, and is deleted after drawing. (matplotlib keeps its own font cache in your home directory.)

| Tool | huitu function | Draws | Panel in `multi_panel_figure` |
|---|---|---|---|
| `xrd_plot` | `plot_xrd` | XRD pattern, stacked patterns, hkl labels | yes |
| `rietveld_plot` | `plot_rietveld` | Rietveld refinement with difference curve | no (own two-panel layout) |
| `xps_plot` | `plot_xps` | XPS spectrum with background and fitted components | yes |
| `raman_plot` | `plot_raman` | Raman spectra, stacked | yes |
| `ftir_plot` | `plot_ftir` | FTIR spectra | yes |
| `uvvis_plot` | `plot_uvvis` | UV-Vis absorbance or Tauc plot | yes |
| `pl_plot` | `plot_pl` | Photoluminescence spectra | yes |
| `thermal_plot` | `plot_thermal` | TGA, DSC, or both | yes |
| `bet_plot` | `plot_bet` | BET isotherm and linear BET plot | no (own two-panel layout) |
| `operando_map_plot` | `plot_operando` | Operando evolution map | yes |
| `nyquist_plot` | `plot_eis` | Nyquist plot, one or more spectra | yes |
| `bode_plot` | `plot_bode` | Bode plot | yes |
| `cv_plot` | `plot_cv` | Cyclic voltammograms | yes |
| `gcd_plot` | `plot_gcd` | Galvanostatic charge-discharge curves | yes |
| `cycle_plot` | `plot_cycle` | Capacity and coulombic efficiency against cycle | yes |
| `tafel_plot` | `plot_tafel` | Tafel plot with linear fit | yes |
| `dqdv_plot` | `plot_dqdv` | Differential capacity (dQ/dV) | yes |
| `band_structure_plot` | `plot_band` | Band structure | yes |
| `dos_plot` | `plot_dos` | Density of states with projections | yes |
| `cohp_plot` | `plot_cohp` | COHP, optional ICOHP | yes |
| `pourbaix_plot` | `plot_pourbaix` | Pourbaix diagram from regions | yes |
| `phase_diagram_plot` | `plot_phase_diagram` | Phase diagram from regions | yes |
| `crystal_structure_plot` | `plot_crystal_ase` | Crystal structure from CIF text, three views (ASE) | no (own three-panel layout) |
| `bar_plot` | `plot_bar` | Grouped or stacked bars | yes |
| `scatter_plot` | `plot_scatter` | Scatter with error bars and linear fit | yes |
| `line_plot` | `plot_line` | Lines, optional right axis | yes |
| `heatmap_plot` | `plot_heatmap` | Heatmap or contour | yes |
| `box_violin_plot` | `plot_box_violin` | Box or violin plot | yes |
| `radar_plot` | `plot_radar` | Radar chart | no (polar axis) |
| `density_plot` | `plot_density` | 2-D density (KDE, hexbin) | yes, except with `marginal` |
| `shap_plot` | `plot_shap` | SHAP-style beeswarm, bar or dependence plot | yes |
| `ridgeline_plot` | `plot_ridgeline` | Ridgeline of distributions | yes |
| `dumbbell_plot` | `plot_dumbbell` | Dumbbell chart | yes |
| `slope_plot` | `plot_slope` | Slope chart | yes |
| `bump_plot` | `plot_bump` | Bump (rank) chart | yes |
| `parallel_coordinates_plot` | `plot_parallel` | Parallel coordinates | yes |
| `waffle_plot` | `plot_waffle` | Waffle chart | yes |
| `streamgraph_plot` | `plot_streamgraph` | Streamgraph | yes |
| `connected_scatter_plot` | `plot_connected_scatter` | Trajectory with direction arrows | yes |
| `operando_waterfall_plot` | `plot_operando_waterfall` | Operando spectra, staggered | yes |
| `operando_contour_plot` | `plot_operando_contour` | Operando contour map | yes |
| `operando_diffmap_plot` | `plot_operando_diffmap` | Operando difference map | yes |
| `operando_peak_evolution_plot` | `plot_operando_peak_evolution` | Fitted peak parameters against a perturbation | yes |
| `operando_echem_plot` | `plot_operando_xrd_echem` | Operando map beside an electrochemistry profile | no (own two-panel layout) |
| `operando_surface_plot` | `plot_operando_3d_surface` | Operando 3-D surface | no (3-D axes) |

Not wrapped: `plot_crystal_vesta`, because it starts the external VESTA program named by an environment
variable. `crystal_structure_plot` draws the same structure through ASE. The test suite fails if a new huitu
release adds a plot function that is neither wrapped nor listed here.

### Multi-panel figures

`multi_panel_figure` takes a list of panels. Each panel names a tool and the arguments you would pass to it.
The whole figure uses one style. Panel letters can be `a`, `(a)`, `A` or none.

![Four panels drawn with multi_panel_figure from made-up data: stacked XRD patterns with hkl labels, an XPS Cu 2p spectrum with fitted components, an XPS spectrum with three components, and Raman spectra stacked by potential](https://raw.githubusercontent.com/kumagallium/huitu-mcp/main/docs/multi-panel-example.png)

This example uses made-up data and is drawn by `scripts/multi_panel_example.py` through the MCP call. It shows
what huitu does as it is: `xps_plot` always labels the x axis "Binding energy (eV)", and fitted components are
filled down to zero.

The same tool in a Graphium note, under the table its values came from (made-up data; the panels were passed
to the tool as JSON):

![A Graphium note with a table of made-up Raman spectra at five potentials and, under it, a multi_panel_figure block: stacked spectra, an operando map, peak heights against potential, and a difference map from 0 V](https://raw.githubusercontent.com/kumagallium/huitu-mcp/main/docs/graphium-multi-panel.png)

Microscope images, reference stick patterns and shaded bands are not part of huitu's plot functions, so they
cannot be drawn here.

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

The rows above were checked with `rietveld_plot`. On 2026-12-18, huitu-mcp 0.2.0 from PyPI was also tried in a
Graphium development build in a browser: Graphium found it by searching "huitu", connected and listed 46 tools,
drew `raman_plot` from the columns of a table in a note, and drew a `multi_panel_figure` with `raman_plot`,
`line_plot`, `operando_map_plot` and `bar_plot` panels. Both figures stayed after reloading the note, and the
tools were not called again. That run showed `operando_map_plot` drawing rows against the wrong ticks when `y`
was given in descending order; 0.2.1 fixes this.

The other tools are checked by the test suite, which draws every tool in the `default` and `nature` presets and
in a multi-panel figure, on macOS and without LaTeX installed. They have not been tried in a host.

Not checked: other MCP Apps hosts (including ChatGPT) and Windows.

When a chat model fills the columns, it copies the numbers into the tool call itself. Check that the plotted
data matches your file.

## Limits

- A column can hold up to 20,000 values, a 2-D table up to 400,000 cells, and a figure up to 40 overlaid series and 12 panels. Thin out larger data before passing it.
- `nyquist_plot` expects −Z″ by default. If your file holds raw Z″, set `negate_imag` to true.
- With 46 tools, the tool list is large (about 96,000 characters of descriptions). Some hosts load it on demand instead of all at once.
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
