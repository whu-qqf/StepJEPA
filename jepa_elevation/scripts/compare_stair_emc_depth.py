"""Compare raw and processed Hiking depth on the same recorded stair trajectories."""
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_wys_emc import SOURCE, replay
from jepa_elevation.iit_baseline import verify_upstream


@torch.inference_mode()
def main():
    import cupy as cp
    from elevation_mapping_cupy.elevation_mapping import ElevationMap
    from elevation_mapping_cupy.parameter import Parameter

    verify_upstream()
    from terrain_reconstruction_mlp import ConditionalUNetRefiner

    torch.set_num_threads(2)
    root = Path("experiments/wys_six_gap")
    videos = root / "emc_unet/videos"
    config = SOURCE / "config/core"
    settings = Parameter(resolution=.05, map_length=4.05, use_chainer=False,
                         weight_file=str(config / "weights.dat"), plugin_config_file=str(config / "plugin_config.yaml"))
    settings.update()
    mapper = ElevationMap(settings)
    prior = torch.load(root / "elev_jepa/best.pt", map_location="cpu", weights_only=True)["model"]["prior_map"]
    model = ConditionalUNetRefiner(2, 16).cuda().eval()
    model.load_state_dict(torch.load(root / "emc_unet/jepa/best.pt", map_location="cpu", weights_only=True)["model"])
    results = {}
    for direction in ("ascent", "down"):
        recording = videos / direction
        fields = ("height_m", "height_valid", "sample_valid", "hiking_delay_frames", "episode_step")
        manifest = json.loads((recording / "manifest.json").read_text())
        chunks = {name: [] for name in fields}
        for shard in manifest["shards"]:
            with np.load(recording / shard["file"]) as data:
                for name in fields:
                    chunks[name].append(data[name])
        data = {name: np.concatenate(values) for name, values in chunks.items()}
        index = np.argwhere(data["sample_valid"] & (data["episode_step"] > np.ceil(data["hiking_delay_frames"])))
        prepared = recording / "emc_depth_eval_targets.npz"
        np.savez_compressed(prepared, index=index, height=data["height_m"], height_valid=data["height_valid"])
        t, e = index.T
        target = torch.from_numpy(data["height_m"][t, e, :, -23:]).cuda()
        valid = torch.from_numpy(data["height_valid"][t, e, :, -23:]).cuda()
        maps = np.empty(target.shape, dtype=np.float32)
        lookup = {tuple(key): i for i, key in enumerate(index)}

        def capture(step, env, estimate):
            maps[lookup[step, env]] = estimate

        scores = {}
        for name in ("raw", "hiking"):
            replay(recording, prepared, prior.numpy(), settings, mapper, cp, on_map=capture, hiking_depth=name == "hiking")
            sparse = torch.from_numpy(maps).cuda()
            observed = sparse.isfinite()
            mean = prior.cuda()
            centered = torch.where(observed, sparse - mean, 0)
            correction = torch.cat([model(x)[:, 0] for x in torch.stack((centered, observed.float()), dim=1).split(128)])
            completed = torch.where(observed, sparse, mean + correction)
            filled = torch.where(observed, sparse, mean)
            scores[name] = dict(windows=len(index), coverage=(observed & valid).sum().item()/valid.sum().item(),
                                emc_mae_cm=(filled-target)[valid].abs().mean().item()*100,
                                elev_jepa_mae_cm=(completed-target)[valid].abs().mean().item()*100)
        results[direction] = scores
        print(direction, scores, flush=True)
    output = videos / "hiking_depth_comparison.json"
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
