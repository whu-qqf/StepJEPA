"""Closed-loop comparisons at 7.16 inch IEEE print width. All geometry in points."""

import csv
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

os.chdir(Path(__file__).resolve().parent)
mpl.rcParams.update(
    {
        "font.family": "Tinos",
        "font.size": 8.1,
        "svg.fonttype": "none",
        "svg.hashsalt": "stepjepa-results",
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
    }
)
# Read the same source table distributed with the editable figure.
methods = ["Hiking", "Depth8-only (S2)", "Ours (Stage 1)", "Ours (Stage 2)", "WYS (privileged)"]
columns = [
    (task, subset, view)
    for task in ("Locomotion", "Corridor")
    for view in ("Clear", "50% strip")
    for subset in ("All", "Sparse")
] + [("Narrow stones", "All", "Clear")]
table = np.full((len(methods), len(columns)), np.nan)
n = np.full(len(methods), -1, dtype=int)
data = Path(os.environ["STEPJEPA_ROOT"]) / "paper/figures/editable/closed_loop_comparison.csv"
with data.open(newline="") as source:
    for row in csv.DictReader(source):
        i = methods.index(row["method"])
        j = columns.index((row["task"], row["subset"], row["view"]))
        assert np.isnan(table[i, j])
        table[i, j] = float(row["percent"])
        if row["task"] == "Narrow stones":
            n[i] = int(row["arrivals"])
            assert int(row["trials"]) == 256 and 0 <= n[i] <= 256
            assert abs(100 * n[i] / 256 - table[i, j]) <= 0.0051
expected = np.ones_like(table, dtype=bool)
expected[-1, [2, 3, 6, 7]] = False
assert np.array_equal(np.isfinite(table), expected)
W, H = 515.52, 185
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.set_axis_off()
ink = "#132d3e"
slate = "#415b6a"
light = "#9db1ba"
teal = "#006e70"
amber = "#b64b19"
pale = "#e2e9eb"
ref = "#63788a"


def txt(x, y, v, pt=8.15, c=ink, b=False, ha="center", **kw):
    ax.text(
        x,
        y,
        v,
        ha=ha,
        va="center",
        fontsize=pt,
        color=c,
        weight="bold" if b else "normal",
        zorder=8,
        **kw,
    )


def line(x, y, u, v, c=light, w=0.5, ls="-", z=2):
    ax.plot([x, u], [y, v], color=c, lw=w, ls=ls, solid_capstyle="butt", zorder=z)


def rect(x, y, w, h, c, g=None):
    ob = Rectangle((x, y), w, h, fc=c, ec="none", zorder=3)
    ob.set_gid(g)
    ax.add_patch(ob)


def mark(x, y, c, sym, z=6):
    ax.plot(
        x,
        y,
        marker=sym,
        ms=4.6 if sym == "o" else 4.25,
        markeredgewidth=0.45,
        markerfacecolor=c,
        markeredgecolor="white",
        zorder=z,
    )


def header(l, r, t):
    txt((l + r) / 2, 6, t, 9.3, ink, True)
    line(l, 14, r, 14, light, 0.65)


left = [87, 170, 252, 335]
width = 66
header(83, 244, "(a)  Locomotion completion (%)")
header(248, 409, "(b)  Corridor traversal (%)")
header(416, 515, "(c)  Narrow stones")
txt(1, 6, "Policy", 9.3, ink, True, "left")
line(1, 14, 77, 14, light, 0.65)
for k, (y, sym, col, lab) in enumerate(
    [(22, "o", teal, "Clear view"), (32, "D", amber, "50% occlusion")]
):
    mark(4, y, col, sym)
    txt(10, y, lab, 7.9, slate, False, "left")
txt(465, 23, "Arrivals in 256 trials", 8.35, ink, True)
txt(465, 34, "4.5 m, clear view", 7.6, slate)
yvals = [51, 73, 95, 117, 143]
for i, (y, m) in enumerate(
    zip(yvals, ["Hiking", "Depth8-only (S2)", "Ours (Stage 1)", "Ours (Stage 2)", "WYS (privileged)"])
):
    txt(1, y, m, 8.75 if i != 4 else 8.1, teal if i == 3 else ref if i == 4 else ink, i == 3, "left")
line(1, 130, 514, 130, light, 0.54, (0, (2, 2)))
line(1, 155, 514, 155, light, 0.62)
for k, (x, j, desc) in enumerate(
    zip(left, [0, 1, 4, 5], ["All terrains", "Sparse", "All corridors", "Sparse"])
):
    txt(x + width / 2, 22, desc, 8.65, ink, True)
    for pct in [0, 50, 100]:
        xx = x + pct * width / 100
        txt(xx, 34, pct, 7.2, slate)
        line(xx, 41, xx, 151, "#cbd7dd", 0.46)
    for i, y in enumerate(yvals):
        v = table[i, j]
        end = x + v * width / 100
        if i == 4:
            line(x, y, end, y, ref, 1.25)
            mark(end, y, ref, "o")
        else:
            v2 = table[i, j + 2]
            end2 = x + v2 * width / 100
            line(x, y - 3, end, y - 3, teal, 1.25)
            line(x, y + 3, end2, y + 3, amber, 1.25)
            mark(end, y - 3, teal, "o")
            mark(end2, y + 3, amber, "D")
    for g, c, yy in [(j, teal, 164), (j + 2, amber, 176)]:
        txt(x + width / 2, yy, "+%.2f" % (table[3, g] - table[1, g]), 8.7, c, True)
txt(1, 164, "Ours (S2) vs.", 8.2, ink, True, "left")
txt(1, 176, "Depth8-only (pp)", 8.2, ink, True, "left")
mark(75, 164, teal, "o")
mark(75, 176, amber, "D")
for i, y in enumerate(yvals):
    x = 418
    unit = 2.02
    # Continuous vector fills plus shared hairline rules keep the grid legible at print size.
    full, tail = divmod(int(n[i]), 8)
    y0 = y - 4 * unit
    color = teal if i != 4 else ref
    rect(x, y0, 32 * unit, 8 * unit, pale, f"trials-{i}")
    if full:
        rect(x, y0, full * unit, 8 * unit, color, f"complete-columns-{i}")
    if tail:
        rect(x + full * unit, y0, unit, tail * unit, color, f"partial-column-{i}")
    for ix in range(1, 32):
        line(x + ix * unit, y0, x + ix * unit, y0 + unit * 8, "white", 0.33, z=5)
    for iy in range(1, 8):
        line(x, y0 + iy * unit, x + 32 * unit, y0 + iy * unit, "white", 0.33, z=5)
    assert full * 8 + tail == n[i]
    txt(508, y, str(n[i]), 9, teal if i == 3 else ref if i == 4 else ink, i == 3, "right")
txt(465, 164, "+%.2f" % ((n[3] - n[1]) * 100 / 256), 8.7, teal, True)
txt(465, 176, "—", 8.1, slate)
for ext in ("png", "svg", "pdf"):
    fig.savefig("closed_loop_comparison." + ext, dpi=400)
svg = Path("closed_loop_comparison.svg")
svg.write_text(
    svg.read_text().replace("font-family: 'Tinos';", "font-family: 'Tinos', 'Times New Roman', serif;")
)
