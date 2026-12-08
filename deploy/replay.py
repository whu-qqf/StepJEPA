"""Replay synchronized G1 observations without sending motor commands."""
import argparse
from pathlib import Path

import numpy as np

from observations import hiking_depth
from runtime import JepaHRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    runtime = JepaHRuntime(args.model, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        depth, state, fpm, transform = (
            data[key] for key in ("depth", "state", "fpm_state", "body_to_scan")
        )
        if not len(depth) or len({len(depth), len(state), len(fpm), len(transform)}) != 1:
            raise ValueError("Expected equal nonempty observation sequences")
        if depth.shape[1:] not in ((36, 64), (18, 32)):
            raise ValueError("Expected raw 36x64 or normalized 18x32 depth")
        results = [
            runtime.step(hiking_depth(image) if image.shape == (36, 64) else image,
                         body, fpm_obs, pose)
            for image, body, fpm_obs, pose in zip(depth, state, fpm, transform)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{
        key: np.stack([x.cpu().numpy() for x in outputs])
        for key, outputs in zip(("action", "height", "footholds"), zip(*results))
    })


if __name__ == "__main__":
    main()
