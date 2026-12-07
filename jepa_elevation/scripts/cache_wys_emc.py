"""Cache causal EMC elevations for the six-terrain completion experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_wys_emc import SOURCE, replay
from jepa_elevation.wmp_data import mask_random_half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", type=int, choices=(0, 50), required=True)
    parser.add_argument("--hiking-depth", action="store_true")
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sparse-raw", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("artifacts/wys_all_raw"))
    parser.add_argument("--random-strip", action="store_true")
    args = parser.parse_args()
    import cupy as cp
    from elevation_mapping_cupy.elevation_mapping import ElevationMap
    from elevation_mapping_cupy.parameter import Parameter

    torch.set_num_threads(2)
    root = Path("experiments/wys_six_gap")
    ready = args.ready or Path("/dev/shm/wys_six_gap/ready")
    output = (args.output or root / ("emc_unet_hiking" if args.hiking_depth else "emc_unet")) / str(args.mask)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ready / "manifest.json").read_text())
    endpoints = None if args.ready else json.loads((root / "common_endpoints.json").read_text())
    prior = torch.load(root / "elev_jepa/best.pt", map_location="cpu", weights_only=True)["model"]["prior_map"].numpy()
    config = SOURCE / "config/core"
    settings = Parameter(resolution=.05, map_length=4.05, use_chainer=False,
                         weight_file=str(config / "weights.dat"), plugin_config_file=str(config / "plugin_config.yaml"))
    settings.update()
    mapper = ElevationMap(settings)
    for split, runs in manifest["runs"].items():
        if not runs:
            continue
        strips = {}
        if args.random_strip and args.mask:
            counts = [manifest["files"][run]["windows"] for run in runs]
            total = sum(counts)
            generator = torch.Generator().manual_seed(611)
            masks = torch.cat([mask_random_half(torch.ones((min(16, total - start), 1, 1, 18, 32), dtype=torch.bool),
                                                generator=generator)[:, 0, 0]
                               for start in range(0, total, 16)])
            strips = dict(zip(runs, masks.split(counts)))
        for run in runs:
            path = output / f"{run}.npz"
            if path.exists():
                continue
            prepared = ready / f"{run}.npz"
            with np.load(prepared) as data:
                index = np.asarray(endpoints[run]) if split == "test" and endpoints is not None else data["index"]
            maps = np.empty((len(index), 21, 23), np.float32)
            lookup = {tuple(key): i for i, key in enumerate(index)}
            written = np.zeros(len(index), dtype=bool)

            def save(step, env, elevation):
                i = lookup[step, env]
                maps[i] = elevation
                written[i] = True

            raw = args.sparse_raw if args.sparse_raw and run.startswith("sparse_footholds_") else args.raw
            if run in strips:
                patterns, groups = np.unique(strips[run].numpy().reshape(len(index), -1), axis=0, return_inverse=True)
                for group, pattern in enumerate(patterns):
                    replay(raw / run, prepared, prior, settings, mapper, cp, index[groups.reshape(-1) == group],
                           on_map=save, hiking_depth=args.hiking_depth, pixel_mask=pattern)
            else:
                replay(raw / run, prepared, prior, settings, mapper, cp, index, args.mask, save, hiking_depth=args.hiking_depth)
            assert written.all()
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, index=index, maps=maps)
            temporary.replace(path)
            print(split, run, len(index), flush=True)


if __name__ == "__main__":
    main()
