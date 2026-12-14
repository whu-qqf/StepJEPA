"""StepJEPA / policy interface and two-stage student training. All coordinates are pt."""

import os
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

os.chdir(Path(__file__).resolve().parent)
mpl.rcParams.update(
    {
        "font.family": "Tinos",
        "font.size": 8,
        "svg.fonttype": "none",
        "svg.hashsalt": "stepjepa",
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "hatch.linewidth": 0.32,
    }
)
W, H = 515.52, 210
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.axis("off")
ink = "#132d3e"
slate = "#425e6c"
light = "#9bafb7"
teal = "#006d6e"
jade = "#118685"
mist = "#e2f3ef"
amber = "#a3431b"
gold = "#bd5927"
D = np.load("../architecture/data.npz")


def cmap(stops):
    return CM.from_list("cells", stops, N=512)


elev = cmap(
    [
        (0, "#182344"),
        (0.21, "#265984"),
        (0.34, "#229699"),
        (0.42, "#83c9b5"),
        (0.505, "#ffedb0"),
        (0.68, "#ed954c"),
        (1, "#933130"),
    ]
)
elev.set_bad("#e1e7e9")
sup = cmap(["#241d3d", "#703459", "#ce5a43", "#fba342", "#ffe6a4"])
depth = cmap(["#112638", "#265878", "#669eb3", "#bdd9d8", "#f7f5e6"])
mem = cmap(["#132d3e", "#175772", "#118b89", "#72cfb6", "#fcf6c2"])


def name(artist, g):
    if g:
        artist.set_gid(g)
    return artist


def text(x, y, t, size=8, color=ink, bold=False, ha="center", g=None, **kw):
    return name(
        ax.text(
            x,
            y,
            t,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            zorder=8,
            **kw,
        ),
        g,
    )


def rect(x, y, w, h, face="none", edge=light, lw=0.5, r=0, z=2, g=None, **kw):
    args = dict(facecolor=face, edgecolor=edge, linewidth=lw, zorder=z, **kw)
    p = (
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=" + str(r), **args)
        if r
        else Rectangle((x, y), w, h, **args)
    )
    return name(ax.add_patch(p), g)


def path(points, c=ink, width=0.86, arrow=False, dash=False, g=None, z=4):
    pts = np.array(points, dtype=float)
    if arrow:
        v = pts[-1] - pts[-2]
        v /= np.linalg.norm(v)
        side = np.array([-v[1], v[0]]) * 1.84
        b = pts[-1] - v * 4.3
        ax.add_patch(Polygon([pts[-1], b + side, b - side], facecolor=c, edgecolor="none", zorder=z))
        pts[-1] = b + v * 0.1
    name(
        ax.plot(
            *pts.T,
            color=c,
            linewidth=width,
            solid_joinstyle="round",
            solid_capstyle="butt",
            linestyle=(0, (3, 2)) if dash else "-",
            zorder=z,
        )[0],
        g,
    )


def arrow(*ps, **kw):
    path(ps, arrow=True, **kw)


def dot(x, y, c=ink):
    ax.add_patch(Circle((x, y), 1.38, fc=c, ec="none", zorder=6))


def tile(g, arr, cm, x, y, w, low=0, high=1, invert=True, frame=slate, z=3):
    a = arr[::-1] if invert else arr
    h, n = a.shape
    colors = cm(np.clip((a - low) / (high - low), 0, 1)).reshape(-1, 4)
    unit = w / n
    # Cells share edges. A narrow same-color stroke prevents white PDF viewer seams.
    j, i = np.indices((h, n))
    o = np.stack([x + i.ravel() * unit, y + j.ravel() * unit], 1)
    poly = o[:, None, :] + np.array([[0, 0], [unit, 0], [unit, unit], [0, unit]])
    p = PolyCollection(
        poly, facecolors=colors, edgecolors=colors, linewidths=0.105, antialiaseds=False, zorder=z
    )
    name(ax.add_collection(p), g)
    rect(x, y, w, h * unit, edge=frame, lw=0.44, z=z + 0.1)
    return unit


def block(x, y, w, h, head, detail, train=False, bg=None, g=None):
    c = amber if train else teal
    rect(x, y, w, h, bg or ("#fff8ef" if train else mist), gold if train else jade, 0.73, 2.5, g=g)
    text(x + w / 2, y + h / 2 - 5, head, 8.6, c, True)
    text(x + w / 2, y + h / 2 + 5, detail, 7.65, ink)


def title(l, r, t):
    text(l + 0.4, 6, t, 9.65, ink, True, ha="left")
    path([(l, 13), (r, 13)], light, 0.62)


# Fig. 2 maps at the same real FPM query locations. Each patch is an explicit 7 by 7 array.
title(1, 191, "(a)  Foothold queries with frozen perception")
title(201, 514.5, "Student policy at 50 Hz")
text(51, 21, "Left", 8.1, ink, True)
text(82, 21, "Right", 8.1, ink, True)
for j, (a, cm, lo, hi, desc) in enumerate(
    [(D["pred"], elev, -1.5, 0, "Height"), (D["support"], sup, 0, 1, "Support")]
):
    y = 27 + j * 29
    text(1, y + 12, desc, 8.35, slate, ha="left")
    for k, (cx, cy) in enumerate(D["anchor"]):
        tile(
            "foot-%d-channel-%d" % (k, j),
            a[cy - 3 : cy + 4, cx - 3 : cx + 4],
            cm,
            39 + 31 * k,
            y,
            24,
            lo,
            hi,
        )
    arrow((97, y + 12), (110, y + 12), c=slate)
    text(148, y + 12, "2 × 7 × 7", 8.65, ink)
text(1, 93, "FPM targets (x, y)", 8.25, slate, ha="left")
text(148, 93, "2 × 2", 8.65, ink)
text(1, 107, "Body state and command", 8.25, slate, ha="left")
text(148, 107, "99", 8.65, ink)
text(148, 21, "Features", 8.25, ink, True)
for y, start in [(93, 72), (107, 98)]:
    arrow((start, y), (110, y), c=slate)
for y in (39, 68, 93, 107):
    path([(171, y), (185, y)], slate, 0.7)
path([(185, 39), (185, 107)], slate, 0.7)
dot(185, 68, slate)
arrow((185, 68), (212, 68), c=slate)
text(199, 61, "299-D", 8.0, teal, True)
# Three hidden layers indicated by tapered stacks.
text(248, 23, "Student actor", 9, teal, True)
layers = [(222, 43, 9), (247, 49, 7), (272, 55, 5)]
for (l, y, n), (r, yy, m) in zip(layers, layers[1:]):
    for i in range(n):
        for j in range(m):
            path([(l, y + 6 * i), (r, yy + 6 * j)], "#9bc4c5", 0.30, z=2)
for k, (x, y, n) in enumerate(layers):
    for j in range(n):
        ax.add_patch(
            Circle(
                (x, y + 6 * j), 2.04, fc=["#c2e7e0", "#70bdb6", "#168482"][k], ec=teal, lw=0.56, zorder=5
            )
        )
    text(x, 100, ["512", "256", "128"][k], 8.3, ink)
arrow((278, 68), (302, 68))
text(337, 23, "29 joint actions", 9, teal, True)
act = np.load("replay.npz")["action"]
for j, val in enumerate(act):
    a = val * 8.5
    rect(
        306 + 2.1 * j,
        min(68, 68 - a),
        1.57,
        abs(a),
        teal if val > 0 else "#526a81",
        "none",
        0,
        g=f"action-{j}",
    )
path([(305, 68), (369, 68)], ink, 0.56)
text(337, 100, "Policy mean", 8, slate)
arrow((372, 68), (411, 68))
# The only embedded raster is the Cycles rendering of the recorded G1.
photo = plt.imread("g1.png")
name(
    ax.imshow(photo, extent=[404, 514.5, 113, 13.5], aspect="auto", interpolation="none", zorder=2),
    "unitree-g1",
)
# Training-only elements have amber outlines. Arrows indicate action choice versus labels.
path([(1, 118), (514.5, 118)], light, 0.6)
for j in range(2):
    x = 1.5 + j * 264
    text(
        x,
        127,
        ["(b)  Stage 1    Risk-based DAgger", "(c)  Stage 2    Teacher-anchored PPO"][j],
        9.6,
        ink,
        True,
        ha="left",
    )
    text(x + 248, 127, ["2,000 iterations", "1,500 iterations"][j], 7.65, slate, ha="right")
    # Only the student can act in stage two. Teacher labels supervise both stages.
    rect(x, 138, 67, 19, mist, jade, 0.7, 2, g="student-" + str(j))
    text(x + 33.5, 147.5, "Student actor", 8.7, teal, True)
    rect(x, 180, 67, 19, "#fff4e9", gold, 0.7, 2, g="teacher-" + str(j))
    text(x + 33.5, 189.5, "WYS teacher", 8.7, amber, True)
    arrow((x + 10, 180), (x + 10, 157), c=gold, dash=True)
    text(x + 15, 168.5, "Imitation loss", 7.9, amber, ha="left")
    if not j:
        arrow((x + 67, 147.5), (x + 82, 147.5), (x + 82, 154), (x + 96, 154), c=teal)
        arrow((x + 67, 189.5), (x + 82, 189.5), (x + 82, 166), (x + 96, 166), c=gold)
        block(x + 96, 146, 63, 28, "Risk switch", "Tilt or error", bg="#f5faf9")
        arrow((x + 159, 160), (x + 170, 160), (x + 170, 152), (x + 181, 152))
        block(x + 181, 138, 67, 28, "Rollout", "Either policy", bg="#f4f8fa")
    else:
        arrow((x + 67, 147.5), (x + 96, 147.5), c=teal)
        block(x + 96, 136, 63, 28, "Sampling", "Student policy", bg="#f5faf9")
        arrow((x + 159, 150), (x + 181, 150), c=teal)
        block(x + 181, 136, 67, 28, "Rollout", "Student only", bg="#f4f8fa")
        text(x + 74, 189.5, "Labels only", 7.7, amber, ha="left", style="italic")
    arrow((x + 214.5, 166 - j * 2), (x + 214.5, 179), c=slate)
    text(x + 220, 172, "GAE", 7.0, slate, ha="left")
    rect(x + 128, 179, 120, 26, "#f1f5f7", "#7894a0", 0.7, 2, g="critic-" + str(j))
    text(x + 188, 186.6, "Privileged critic", 8.5, ink, True)
    text(x + 188, 197.5, ["Fit returns during imitation", "Value update during PPO"][j], 7.8, slate)
path([(257.5, 121), (257.5, 207)], light, 0.6)
for ext in ("svg", "pdf", "png"):
    fig.savefig("stepjepa_three_stage_control." + ext, dpi=400)
svg = Path("stepjepa_three_stage_control.svg")
text_svg = svg.read_text().replace(
    "font-family: 'Tinos';", "font-family: 'Tinos', 'Times New Roman', serif;"
)
svg.write_text("\n".join(line.rstrip() for line in text_svg.splitlines()) + "\n")
