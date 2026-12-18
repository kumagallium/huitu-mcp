# README の多パネルの見本を描く。MCP の呼び出し（JSON の引数）を通す。データは作り物
# 実行: uv run python scripts/multi_panel_example.py
import asyncio, base64
import numpy as np
from huitu_mcp import server

rng = np.random.default_rng(0)
g = lambda x, c, w, h: h * np.exp(-((x - c) ** 2) / (2 * w**2))
tt = np.linspace(10, 70, 1200)
cu2o = g(tt, 36.4, .12, 1) + g(tt, 42.3, .12, .35) + g(tt, 61.4, .12, .3) + .02 * rng.random(tt.size)
hcu = cu2o * .8 + g(tt, 43.3, .12, .5) + g(tt, 50.4, .12, .2)
be = np.linspace(925, 960, 700)
bkg = 0.1 + 0.004 * (be - 925)
c1, c0, c2 = g(be, 932.4, .7, 1.0), g(be, 932.6, .6, .5), g(be, 934.5, 1.4, .3)
sat = g(be, 952.2, .8, .5)
raw = bkg + c1 + c0 + c2 + sat + .01 * rng.standard_normal(be.size)
ke = np.linspace(910, 920, 400)
lm = [g(ke, 915.2, .6, 1), g(ke, 916.1, .5, .6), g(ke, 916.7, .5, .4)]
lraw = sum(lm) + .01 * rng.standard_normal(ke.size)
rs = np.linspace(150, 800, 600)
ram = [(g(rs, 218, 12, a) + g(rs, 630, 18, a * .6) + .05 * rng.standard_normal(rs.size)) for a in (1, .5, .3, .2, .1, .05)]
L = lambda a: [round(float(v), 5) for v in a]

panels = [
    {"tool": "xrd_plot", "arguments": {"two_theta": L(tt), "intensity": L(cu2o), "label": "Cu2O bulk",
        "more_series": [{"y": L(hcu), "label": "h-Cu/Cu2O MPs"}],
        "hkl_positions": [36.4, 43.3, 50.4], "hkl_labels": ["Cu2O (111)", "Cu (111)", "Cu (200)"]}},
    {"tool": "xps_plot", "arguments": {"binding_energy": L(be), "intensity": L(raw), "label": "Cu 2p",
        "baseline_y": L(bkg), "fits": [{"y": L(bkg + c1), "label": "Cu+"}, {"y": L(bkg + c0), "label": "Cu0"}, {"y": L(bkg + c2), "label": "Cu2+"}]}},
    {"tool": "xps_plot", "arguments": {"binding_energy": L(ke), "intensity": L(lraw), "label": "Cu LMM",
        "fits": [{"y": L(lm[0]), "label": "Cu+"}, {"y": L(lm[1]), "label": "Cu2+"}, {"y": L(lm[2]), "label": "Cu0"}]}},
    {"tool": "raman_plot", "arguments": {"raman_shift": L(rs), "intensity": L(ram[0]), "label": "Initial",
        "more_series": [{"y": L(r), "label": f"-{v} V"} for r, v in zip(ram[1:], ("0.2", "0.3", "0.4", "0.5", "0.6"))]}},
]
res = asyncio.run(server.mcp.call_tool("multi_panel_figure", {"panels": panels, "columns": 2, "journal": "acs"}))
content = res.content if hasattr(res, "content") else (res[0] if isinstance(res, (tuple, list)) and not hasattr(res[0], "type") else res)
img = [c for c in content if c.type == "image"][0]
open("docs/multi-panel-example.png", "wb").write(base64.b64decode(img.data))
print([c.text for c in content if c.type == "text"])
