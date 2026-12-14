import sys

"""Compose the two single-column plates and export sampled profiles."""
import json
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

os.chdir(Path(__file__).resolve().parent)
G = json.load(open("views.json"))
raw = np.load("raw.npz")
ink = "#132d3e"
teal = "#006f72"
light = "#DFF3F1"
slate = "#587184"
rust = "#bd4a13"
orange = "#ea5b14"
mpl.rcParams.update(
    {
        "font.family": "Tinos",
        "font.size": 8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "hatch.linewidth": 0.33,
        "lines.solid_capstyle": "round",
    }
)


def save(fig, name):
    fig.savefig(name + ".pdf", dpi=650, facecolor="white")
    fig.savefig(name + ".png", dpi=600, facecolor="white")
    plt.close(fig)


def figure_one():
    g = G[2]
    xc, yc, zc = g["cam"]
    top, bottom = g["slopes"]
    (_, left, h), (a, b, floor), (c, d, h), (e, f, floor), (u, v, h) = g["spans"][1:6]
    start = xc + (h - zc) / bottom
    end = xc + (h - zc) / top
    shadow = zc + (h - zc) * (f - xc) / (e - xc)
    assert c < start < d and u < end < v and floor < shadow < h
    xmin, xmax = -1.01, 1.76
    zmin, zmax = -2.07, 0.88
    fig = plt.figure(figsize=(3.48, 3.48 * (zmax - zmin) / (xmax - xmin)))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(xmin, xmax), ylim=(zmin, zmax))
    ax.axis("off")

    def txt(x, y, t, ha="center", size=8, co=ink, **kw):
        return ax.text(x, y, t, fontsize=size, color=co, ha=ha, va="center", zorder=12, **kw)

    def line(x, y, X, Y, color=slate, lw=0.55, ls="-", z=2):
        ax.plot([x, X], [y, Y], color=color, lw=lw, ls=ls, zorder=z)

    def pointer(x, y, X, Y, col=ink, sty="-|>"):
        ax.annotate(
            "",
            xy=(X, Y),
            xytext=(x, y),
            arrowprops=dict(arrowstyle=sty, shrinkA=0, shrinkB=0, mutation_scale=6, lw=0.58, color=col),
            zorder=9,
        )

    def poly(P, col, zo):
        ax.add_patch(Polygon(P, color=col, lw=0, zorder=zo))

    # Vertical scale, horizontal sample span, and limits of the map.
    lo, hi = -0.61, 1.17
    ax.add_patch(Rectangle((-0.30, -1.5), 1.1, 2.0, fc="#f4f8fa", lw=0, zorder=0))
    line(-0.64, -1.84, -0.64, 0.55, ink)
    for z, t in [(0.50, "+0.50"), (0, "0"), (-1.5, "−1.50")]:
        txt(-0.684, z, t, "right", 7.6)
        line(-0.668, z, -0.61, z, ink)
        line(lo, z, hi, z, "#879dac" if z != 0 else "#7993a4", 0.55, (0, (4, 2)), 2)
    txt(-0.951, -0.60, "Height relative to torso (m)", rotation=90, size=8.1)
    for x in [-0.3, 0.8]:
        line(x, -1.5, x, 0.73, "#a0b4c1", 0.58, (0, (2, 2)), 1)
    txt(0.25, 0.802, "Local map extent", size=8.5, weight="bold")
    pointer(-0.30, 0.692, 0.80, 0.692, slate, "<->")
    txt(-0.30, 0.805, "−0.30 m", size=7.3)
    txt(0.8, 0.805, "+0.80 m", size=7.3)
    # Profile of the recorded gap course and the centre-column depth frustum.
    poly(
        [
            (lo, h),
            (a, h),
            (a, floor),
            (b, floor),
            (b, h),
            (e, h),
            (e, floor),
            (f, floor),
            (f, h),
            (hi, h),
            (hi, -1.93),
            (lo, -1.93),
        ],
        "#c8d5de",
        2,
    )
    for l, r in [(lo, a), (b, e), (f, hi)]:
        line(l, h, r, h, ink, 0.93, "-", 3)
    for l, r in [(a, b), (e, f)]:
        ax.add_patch(
            Rectangle(
                (l, floor),
                r - l,
                -1.50 - floor,
                fc="#fff2df",
                hatch="////",
                ec="#cc915b",
                lw=0,
                zorder=3,
            )
        )
        line(l, h, l, floor, ink, 0.76, "-", 5)
        line(r, h, r, floor, ink, 0.76, "-", 5)
        line(l, floor, r, floor, ink, 0.76, "-", 5)
        line(l, -1.50, r, -1.50, orange, 1.65, "-", 9)
    line(lo, -1.50, hi, -1.50, rust, 0.6, (0, (3, 2)), 6)
    poly([(xc, zc), (start, h), (d, h), (f, shadow), (f, h), (end, h)], "#cdece8", 3)
    for tgt in (start, end):
        line(xc, zc, tgt, h, teal, 0.75, "-", 4)
    line(xc, zc, e, h, teal, 0.55, (0, (2, 2)), 4)
    line(e, h, f, shadow, teal, 0.55, (0, (2, 2)), 4)
    line(start, h, d, h, teal, 1.65, "-", 7)
    line(u, h, end, h, teal, 1.65, "-", 7)
    ax.imshow(
        plt.imread("sideclamp.png"),
        extent=(-0.8, 0.8, -0.94, 0.66),
        origin="upper",
        interpolation="none",
        zorder=6,
    )
    for x, z, col in [(xc, zc, teal), (0, 0, rust)]:
        ax.scatter([x], [z], s=19, c=col, edgecolors="white", lw=0.85, zorder=11)
    line(-0.43, 0.034, -0.21, 0.034, slate, 0.58, "-", 9)
    line(-0.21, 0.034, 0, 0, slate, 0.58, "-", 9)
    txt(-0.559, 0.138, "Torso", "left", 7.8)
    line(xc + 0.039, zc, 0.48, 0.312, slate, 0.6, "-", 9)
    line(0.48, 0.312, 0.88, 0.312, slate, 0.6, "-", 9)
    txt(0.92, 0.312, "Depth camera", "left", 8.0)
    txt(0.582, -0.567, "View", size=8.2, co=teal)
    txt(1.19, 0.50, "Upper limit", "left", 7.6)
    txt(1.19, -1.5, "Lower limit", "left", 7.6, rust)
    txt(-0.425, -0.365, "Blind\nspot", "center", 8.0, linespacing=1.0)
    pointer(-0.392, -0.478, -0.242, -0.672, ink)
    txt(1.19, -1.16, "Occluded\nfloor", "left", 8, linespacing=1)
    pointer(1.14, -1.19, 0.695, -1.747, slate)
    txt(0.28, -2.0, "Forward direction", size=7.8)
    pointer(0.68, -2.0, 1.05, -2.0, ink)
    save(fig, "elevation_clamp_schematic")


def figure_six():
    fig = plt.figure(figsize=(3.48, 3.65))
    dep = LinearSegmentedColormap.from_list("depth", ["#0c2133", "#527382", "#aec3c7", "#eff3f0"])
    legend = [
        Line2D([], [], color=ink, dashes=(2.4, 1.55), lw=1.0),
        Line2D(
            [],
            [],
            color=orange,
            lw=1.12,
            marker="o",
            markersize=3,
            markeredgecolor="white",
            markeredgewidth=0.42,
        ),
    ]
    fig.legend(
        legend,
        ["Clamped reference", "StepJEPA"],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=8.25,
        handlelength=2.1,
        columnspacing=1.5,
        handletextpad=0.6,
        bbox_to_anchor=(0.5, 1.02),
    )
    data = []
    for index, j in enumerate([0, 1, 2, 3]):
        g = G[j]
        r = g["row"]
        h = raw["pred"][j, 0, r]
        ref = raw["gt"][j, r].clip(-1.5, 0.5)
        x = np.arange(-6, 17) * 0.05
        col = index % 2
        row = index // 2
        letter = "abcd"[index]
        left = 0.019 + col * 0.493
        w = 0.469
        ht = w * 3.48 / 3.65 * 0.899
        base = 0.533 if row == 0 else 0.059
        ax = fig.add_axes([left, base, w, ht])
        cx = 0.25
        cz = -0.61 if not row else -0.91
        scale = np.cos(np.deg2rad(10))
        size = 1.32
        ax.imshow(
            plt.imread("side" + str(j) + ".png"),
            extent=[cx - 0.66, cx + 0.66, cz - 0.66 / scale, cz + 0.66 / scale],
            aspect="auto",
            interpolation="none",
        )
        ax.set_xlim(-0.363, 0.863)
        z0 = -1.11 if not row else -1.582
        ax.set_ylim(z0, z0 + 1.226 * 0.899 / scale)
        ax.set_facecolor("#f1f5f7")
        for side in ax.spines.values():
            side.set_linewidth(0.38)
            side.set_color("#adbec7")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot(x, ref, c="white", lw=1.7)
        ax.plot(x, h, c="white", lw=2.05)
        ax.plot(x, ref, c=ink, lw=0.99, dashes=(2.45, 1.6))
        ax.plot(
            x,
            h,
            c=orange,
            lw=1.02,
            marker="o",
            markersize=2.5,
            markeredgewidth=0.4,
            markeredgecolor="white",
        )
        ins = ax.inset_axes([0.69, 0.801, 0.294, 0.181])
        ins.imshow(raw["depth"][j], interpolation="nearest", cmap=dep, vmin=0, vmax=1, aspect="auto")
        ins.set_xticks([])
        ins.set_yticks([])
        for spine in ins.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(0.65)
        task = "Stairs" if not row else "Double gap"
        fig.text(
            left + w * 0.5,
            base - 0.026,
            "(" + letter + ")  " + task + ", %.2f s" % g["t"],
            ha="center",
            va="center",
            size=8.0,
        )
        for xx, z, truth, cl in zip(x, h, raw["gt"][j, r], ref):
            data.append([letter, g["e"], g["t"], g["t"] - 0.02, g["y"], xx, z, truth, cl])
    import csv

    with open("profiles.csv", "w") as fp:
        dst = csv.writer(fp)
        dst.writerow(
            [
                "panel",
                "env",
                "decision_s",
                "depth_s",
                "slice_y_m",
                "x_m",
                "stepjepa_z_m",
                "raw_reference_z_m",
                "clamped_reference_z_m",
            ]
        )
        dst.writerows(data)
    save(fig, "foot_slice_2x2")


if "1" in sys.argv:
    figure_one()
if "6" in sys.argv:
    figure_six()
