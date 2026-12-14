"""Draw the occlusion comparison at the actual two-column print size."""

import json
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

os.chdir(Path(__file__).resolve().parent)
mpl.rcParams.update(
    {
        "font.family": "Tinos",
        "font.size": 8,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "hatch.linewidth": 0.4,
        "text.color": "#172f40",
    }
)
s = np.load("selected.npz")
picks = json.loads(Path("validation.json").read_text())["picks"]
navy = "#132d3e"
teal = "#006f72"
muted = "#405561"
gray = "#e1e7e9"


def colors(name, stops):
    return LinearSegmentedColormap.from_list(name, stops, N=512)


elev = colors(
    "tread",
    [
        (0, "#182344"),
        (0.21, "#265984"),
        (0.34, "#229699"),
        (0.42, "#83c9b5"),
        (0.505, "#ffedb0"),
        (0.68, "#ed954c"),
        (1, "#933130"),
    ],
)
elev.set_bad(gray)
support = colors("support", ["#241d3d", "#703459", "#ce5a43", "#fba342", "#ffe6a4"])
depth = colors("range", ["#112638", "#265878", "#669eb3", "#bdd9d8", "#f7f5e6"])
W, H = 515.52, 282
fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")


def txt(x, y, t, n=8, c=navy, **kw):
    fig.text(x / W, y / H, t, ha="center", va="center", fontsize=n, color=c, **kw)


def axes(x, y, w, h, frame=True):
    a = fig.add_axes([(x - w / 2) / W, (y - h / 2) / H, w / W, h / H])
    a.set_xticks([])
    a.set_yticks([])
    for edge in a.spines.values():
        edge.set_visible(frame)
        edge.set_linewidth(0.26)
        edge.set_color("#768894")
    return a


def scale(x, w, title, cmap, lo, hi, ticks):
    ax = axes(x, 14, w, 4)
    ax.imshow(
        np.linspace(lo, hi, 512)[None], cmap=cmap, vmin=lo, vmax=hi, aspect="auto", extent=[lo, hi, 0, 1]
    )
    txt(x, 23, title, 7.55)
    for v in ticks:
        txt(x + w * ((v - lo) / (hi - lo) - 0.5), 6.1, ("%g" % v).replace("-", "−"), 7)


xs = [51, 149, 236, 316, 396, 476]
for j, t in enumerate(["Terrain", "Masked depth", "Coarse BEV", "StepJEPA", "Reference", "Support"]):
    txt(xs[j], 275.4, t, 9.3, teal if j == 3 else navy, weight="bold")
for i, (name, y) in enumerate(zip(["Stepping stones", "Concentric gaps", "Boxes"], [235, 155, 75])):
    p = picks[i]
    a = axes(xs[0], y, 99, 99 / 1.416, False)
    a.imshow(plt.imread(f"terrain{i}.png"), interpolation="antialiased")
    a.set_axis_off()
    txt(xs[0], y - 39.2, f"({chr(97 + i)}) {name}", 8.15)
    d = axes(xs[1], y, 84, 84 * 18 / 32)
    d.imshow(
        2.5 * s["depth"][i, -1], origin="upper", cmap=depth, vmin=0, vmax=2.5, interpolation="nearest"
    )
    yy, xx = np.where(s["mask"][i])
    b = (xx.min() - 0.5, yy.min() - 0.5)
    d.add_patch(
        Rectangle(b, np.ptp(xx) + 1, np.ptp(yy) + 1, fc="#f4f5f5", ec="#a4afb4", lw=0.23, hatch="//////")
    )
    coarse = np.ma.masked_where(s["bev"][i, -1, 1] <= 0, s["bev"][i, -1, 0] - 0.5)
    for j, g in enumerate((coarse, s["pred"][i], s["gt"][i].clip(-1.5, 0.5), s["support"][i])):
        ax = axes(xs[j + 2], y, 71, 71 * 21 / 23)
        if j < 3:
            assert g.min() >= -1.50001 and g.max() <= 0
            ax.imshow(g, cmap=elev, origin="lower", interpolation="nearest", vmin=-1.5, vmax=0)
        else:
            ax.imshow(g, cmap=support, origin="lower", interpolation="nearest", vmin=0, vmax=1)
            ax.contour(g, [0.5], colors="white", linewidths=0.55)
    txt(xs[2], y - 39.2, f"{p['visible_count']} / 483 cells", 7.5, muted)
    txt(xs[3], y - 39.2, "MAE %.1f cm" % p["mae_cm"], 7.5, teal)
scale(xs[1], 80, "Depth (m)", depth, 0, 2.5, [0, 1.25, 2.5])
scale(xs[3], 219, "Torso-relative elevation (m)", elev, -1.5, 0, [-1.5, -1, -0.5, 0])
scale(xs[5], 67, "Support score", support, 0, 1, [0, 0.5, 1])
for y, cap, hatch in [(20, "Occluded", True), (8, "Unobserved", False)]:
    a = axes(23, y, 13, 7, False)
    a.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#f4f5f5" if hatch else gray,
            edgecolor="#a4afb4",
            lw=0.45,
            hatch="//////" if hatch else None,
        )
    )
    fig.text(35 / W, y / H, cap, fontsize=7.6, va="center", color=muted)
for ext in ("pdf", "png"):
    fig.savefig("occlusion_completion_qualitative." + ext, dpi=480)
