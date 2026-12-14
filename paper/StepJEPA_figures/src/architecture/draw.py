"""StepJEPA / reconstruction, alignment and the two-foot query. All coordinates are pt."""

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
W, H = 515.52, 194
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
D = np.load("data.npz")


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


title(1, 129, "(a)  Depth projection")
title(139, 316, r"(b)  Online encoder $E_{\theta}$ and spatial memory")
title(326, 514.5, "(c)  Reconstruction and foothold queries")
# A. Snapshot of depth history. All three visible frames come from one window.
for n, k in enumerate([0, 4, 7]):
    xx = 1.5 + 4 * n
    yy = 29 + 4 * n
    tile(f"depth-frame-{k}", D["depth"][k], depth, xx, yy, 49, invert=False, z=2 + n)
text(30, 76, "8 × 18 × 32", 7.9)
text(28, 21, "Depth history", 8.3, ink, True)
arrow((61, 50), (82.5, 50), g="backprojection")
coarse = D["coarse"]
tile("return-mask", coarse[1], cmap(["#f5f8fa", "#26757a"]), 84, 27, 39)
tile(
    "coarse-elevation",
    np.ma.masked_where(coarse[1] < 0.5, coarse[0] - 0.5),
    elev,
    89,
    32,
    39,
    -1.5,
    0,
    z=3.5,
)
text(106, 76, "2 × 21 × 23", 7.9)
text(97, 21, "Coarse BEV", 8.2, ink, True, ha="center")
rect(2, 88, 125, 25, "#f3f7f9", "#92a9b2", 0.63, 2.4, g="body-history")
text(64.5, 95.6, "Proprioception and command", 8.25, ink, True)
text(64.5, 105.6, "8 × 99", 7.9, slate)
# B. The encoder recurs over the window. The training branch below has
# matching layers, with its own parameters updated by EMA.
rect(133, 29, 130, 89, "#f4faf9", "#91bbb7", 0.55, 3, z=0, g="online-encoder")
arrow((129, 50), (138, 50))
block(138, 35, 54, 30, "Conv + FiLM", "2 → 32 → 64", bg="#f1f9f8", g="encoder")
arrow((192, 50), (206, 50))
text(199, 42, r"$\mathbf{u}_t$", 8.5)
block(206, 35, 52, 30, "Spatial SRU", "Gated update", g="spatial-sru")
arrow((258, 50), (270.5, 50))
for n in range(2):
    rect(271.5 + 3 * n, 26 + 3 * n, 38, 38 * 21 / 23, "#b2d9d5" if n == 0 else "#61a7a5", teal, 0.6)
rms = D["rms"]
tile("rms-of-hidden-state", rms, mem, 277.5, 32, 38, rms.min(), rms.max())
text(294, 76, "64 × 21 × 23", 7.9)
path([(127, 100.5), (164.5, 100.5)], slate)
dot(164.5, 100.5, slate)
arrow((164.5, 100.5), (164.5, 65), c=slate)
arrow((164.5, 100.5), (204, 100.5), c=slate)
text(184, 92, r"$\mathbf{v},\,\omega$", 8.7, slate)
block(204, 88, 54, 25, "Ego-warp", "SE(2)", bg="#f1f9f8", g="warp")
arrow((231, 88), (231, 65), c=teal)
text(235, 77.5, r"$\mathbf{h}_{t-1}$", 9.1, teal, ha="left")
wave = np.linspace(0, 1, 26)
path(
    list(zip(235.6 + wave * 4, 72.9 - 0.5 * np.sin(2 * np.pi * wave))),
    teal,
    0.64,
    g="aligned-state-accent",
)
arrow((287, 81), (287, 100.5), (258, 100.5), c=teal, g="state-feedback")
text(275, 92, r"$\mathbf{h}_{t-1}$", 9, teal)
# C. Skip concatenation enters the last full-resolution U-Net stage.
path([(122, 27), (122, 21), (260, 21)], slate, 0.68)
text(
    231,
    21,
    r"Skip connection from $\mathbf{C}_t$",
    7.85,
    slate,
    bbox=dict(fc="white", ec="none", pad=0.52),
)
arrow((260, 21), (364, 21), (364, 36), width=0.68, c=slate, g="coarse-skip")
arrow((316.5, 50), (330, 50))
for j, (x, y, w, h, col) in enumerate(
    [
        (330, 36, 5.5, 28, "#9fd3d1"),
        (337, 48, 6, 21, "#4c9e9d"),
        (345, 60, 7, 14, teal),
        (354, 48, 6, 21, "#4c9e9d"),
        (361.5, 36, 5.5, 28, "#9fd3d1"),
    ]
):
    rect(x, y, w, h, col, teal, 0.52, g=f"refiner-{j}")
path([(335.5, 39), (361.5, 39)], teal, 0.65)
path([(343, 50), (354, 50)], teal, 0.65)
text(348.5, 83, "2-level U-Net", 8.1, ink, True)
path([(367, 50), (376, 50), (376, 93)], slate)
dot(376, 50, slate)
arrow((376, 50), (376, 37), (387, 37), c=slate)
arrow((376, 93), (387, 93), c=slate)
for k, (label, g, a, cm, lo, hi, y) in enumerate(
    [
        ("Elevation", "height", D["pred"], elev, -1.5, 0, 18),
        ("Support", "support", D["support"], sup, 0, 1, 74),
    ]
):
    d = tile(g, a, cm, 388, y, 42, lo, hi)
    text(409, y + 44, label, 8.2, ink, True)
    arrow((432, y + 19), (450, y + 19), c=slate)
    for side, (cx, cy) in enumerate(D["anchor"]):
        x0 = 388 + (cx - 3) * d
        y0 = y + (20 - cy - 3) * d
        rect(x0, y0, d * 7, d * 7, edge=ink, lw=1.18, z=5)
        rect(
            x0,
            y0,
            d * 7,
            d * 7,
            edge="white",
            lw=0.72,
            z=6,
            linestyle="-" if side == 0 else (0, (2, 1.2)),
        )
        field = a[cy - 3 : cy + 4, cx - 3 : cx + 4]
        assert field.shape == (7, 7)
        tile(f"{g}-query-{side}", field, cm, 453 + 34 * side, y + 6, 25.5, lo, hi)
        if k == 0:
            text(465.75 + 34 * side, 19, ["Left", "Right"][side], 7.85, ink, True)
text(483, 62, "7 × 7 patches", 8.2, teal, True)
text(483, 71, "at FPM targets", 7.9, slate)
text(483, 116, "To actor", 8.25, teal, True)
# D. The target is drawn collapsed along time, with the same two spatial
# blocks and motion compensation as the online encoder. Only weights follow EMA.
rect(1, 126, 513.5, 67, "#fff9f3", "none", 0, z=-1, g="training-region")
path([(1, 126), (514.5, 126)], "#dfaf94", 0.55, z=0)
text(6, 145, "(d)  JEPA", 10.1, amber, True, ha="left")
text(6, 158, "Joint-embedding", 8.15, ink, ha="left")
text(6, 169, "prediction", 8.15, ink, ha="left")
text(6, 184, "Training only", 8.2, amber, True, ha="left")
tile("supervisory-reference", D["reference"], elev, 85, 143, 40, -1.5, 0)
text(105, 187, "Reference BEV", 7.8, ink, True)
rect(133, 141, 130, 48, "#fff3e6", "#d99a6e", 0.58, 3, z=0, g="target-encoder")
text(198, 149, r"Target encoder $E_{\xi}$", 9.1, amber, True)
arrow((125.5, 171), (138, 171), c=gold)
block(138, 158, 54, 26, "Conv + FiLM", "2 → 32 → 64", True, g="target-spatial")
arrow((192, 171), (206, 171), c=gold)
block(206, 158, 52, 26, "Spatial SRU", "Warp + gate", True, g="target-recurrence")
# Body state is shared as data. The dashed arrow updates parameters only.
arrow((64.5, 113), (64.5, 121.5), (145, 121.5), (145, 141), c=slate, g="same-state")
text(106, 133, "Same body history", 7.8, slate)
arrow((198, 118), (198, 141), c=teal, dash=True, width=1.15, g="ema-update")
text(204, 133, "EMA 0.996", 8.2, teal, True, ha="left")
# Both embeddings refer to the same cell at the same time.
arrow((258, 171), (311, 171), c=gold, g="target-embedding")
text(287, 181, "Stop gradient", 7.35, amber)
text(287, 161, r"$\mathrm{sg}(\mathbf{h}^{\star}_t)$", 9.4, amber)
block(311, 156, 52, 29, "Alignment", "Smooth L1", True, bg="#fce4cd", g="align")
text(337, 147, "Same time and cell", 7.85, ink)
arrow((395, 171), (363, 171), c=gold)
text(379, 161, r"$Q(\mathbf{h}_t)$", 8.7, amber)
block(395, 156, 53, 29, "Predictor", r"Convolution $Q$", True, g="predictor")
block(456, 156, 56, 29, "SIGReg", "1 × 1 projection", True, g="sigreg")
# The online branch feeds both training heads directly from the recurrent state.
dot(319, 50, teal)
arrow((319, 50), (319, 133), (421.5, 133), (421.5, 156), c=teal, g="training-tap")
dot(421.5, 133, teal)
arrow((421.5, 133), (484, 133), (484, 156), c=teal, g="sigreg-tap")
text(325, 121, r"Online state $\mathbf{h}_t$", 8.3, teal, ha="left")
for ext in ("svg", "pdf", "png"):
    fig.savefig("stepjepa_reconstructor." + ext, dpi=360)

svg = Path("stepjepa_reconstructor.svg")
text_svg = (
    svg.read_text()
    .replace("font-family: 'Tinos';", "font-family: 'Tinos', 'Times New Roman', serif;")
    .replace("font-family: 'STIXGeneral';", "font-family: 'STIXGeneral', 'Times New Roman', serif;")
)
svg.write_text("\n".join(line.rstrip() for line in text_svg.splitlines()) + "\n")
