"""Plot a valid frame with the largest observed local terrain height range."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(directory):
    best, best_span = None, -1.
    for path in sorted(directory.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            for t, env in np.argwhere(data["sample_valid"]):
                mask = data["projected_valid"][t, env] & data["height_valid"][t, env]
                heights = data["height_m"][t, env][mask]
                span = float(np.ptp(heights)) if len(heights) else -1.
                if span > best_span:
                    best_span = span
                    best = {k: data[k][t, env].copy() for k in
                            ["depth_m", "depth_valid", "height_m", "projected_height_m", "step", "episode_id"]}
                    best["env"] = int(env)
    if best is None:
        raise ValueError("No valid frame with projected overlap")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    depth = np.where(best["depth_valid"], best["depth_m"], np.nan)
    gt, projected = best["height_m"], best["projected_height_m"]
    vmin, vmax = np.nanmin(gt), np.nanmax(gt)
    if vmax-vmin < .001:
        vmin, vmax = vmin-.001, vmax+.001
    for i, (ax, title, value) in enumerate(zip(axes,
            ["Optical depth (m)", "GT relative height (m)", "Projected height (m)", "Projection - GT (m)"],
            [depth, gt, projected, projected-gt])):
        options = {"origin": "upper"} if i == 0 else {
            "origin": "lower", "extent": [-.825, .825, -.525, .525]}
        if i in (1, 2):
            options.update(vmin=vmin, vmax=vmax)
        if i == 3:
            bound = max(.00001, float(np.nanmax(np.abs(value))))
            options.update(vmin=-bound, vmax=bound, cmap="coolwarm")
        im = ax.imshow(value, **options)
        ax.set_title(title)
        ax.set_xlabel("pixel u" if i == 0 else "map X (m)")
        ax.set_ylabel("pixel v" if i == 0 else "map Y (m)")
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.suptitle(f"step={best['step']}, env={best['env']}, episode={best['episode_id']}; "
                 f"observed GT height range={best_span:.3f} m; clean ground-only depth")
    fig.tight_layout()
    destination = directory / "geometry_terrain_example.png"
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
