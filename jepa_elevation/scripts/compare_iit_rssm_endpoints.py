"""Evaluate IIT and RSSM on the same held-out trajectory endpoints."""
import argparse
import json
from pathlib import Path

from evaluate_wmp_checkpoint import WMPHeight, WMPHikingDataset, DataLoader, evaluate, torch
from train_iit_author_protocol import IITAuthorSequence, evaluate_endpoints, iit

ROOT = Path("experiments")
IIT_RUN = ROOT / "iit_author_protocol/verified_formal"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = torch.load(IIT_RUN / "best.pt", weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    ready = Path(config["ready"])
    sequence = IITAuthorSequence(ready, "test", config["segment_length"])
    sequence.set_default_joint_pos(config["default_joint_pos_rad"])
    windows = WMPHikingDataset(ready, "test")
    assert [r["name"] for r in sequence.runs] == [r["name"] for r in windows.runs]
    lookup = {key: i for i, key in enumerate(windows.index)}
    endpoints = [(r, s + sequence.length - 1, e) for r, s, e in sequence.index]
    assert len(endpoints) == len(set(endpoints)) == 6912
    subset = torch.utils.data.Subset(windows, [lookup[key] for key in endpoints])
    models = {}
    for variant in ("full", "zero"):
        for seed in (7, 17, 27):
            reference = json.loads((ROOT / f"wmp_paired/holdout_{variant}_{seed}.json").read_text())
            saved = torch.load(reference["checkpoint"], weights_only=True, map_location="cpu")
            state = saved["model"]
            model = WMPHeight(state["state_mean"], state["state_std"], state["prior_map"],
                              state["action_scale"], float(state["height_scale"]), device=args.device)
            model.to(args.device).load_state_dict(state)
            scores = evaluate(model, DataLoader(subset, batch_size=16), state["prior_map"],
                              zero_action_block=(variant == "zero"))
            models[f"{variant}_{seed}"] = scores
            print(variant, seed, scores["model"]["all"]["mae_m"], flush=True)

    model = iit.build_terrain_reconstructor(config["model"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    mean, scale = config["target_mean"], config["target_std"]
    iit_scores = evaluate_endpoints(model, sequence, args.device, mean, scale)
    recorded = json.loads((IIT_RUN / "results.json").read_text())["test"]
    for region, score in iit_scores.items():
        assert score["cells"] == recorded[region]["cells"]
        assert abs(score["mae_m"] - recorded[region]["mae_m"]) < 1e-5
        assert all(run["model"][region]["cells"] == score["cells"] for run in models.values())
    scene_scores = {}
    for rid, run in enumerate(sequence.runs):
        indices = [entry for entry in sequence.index if entry[0] == rid]
        from copy import copy
        scene = copy(sequence)
        scene.index = indices
        scene_scores[run["name"]] = evaluate_endpoints(model, scene, args.device, mean, scale)
        for region, score in scene_scores[run["name"]].items():
            assert all(m[f"run_{rid}"][region]["cells"] == score["cells"] for m in models.values())
    args.output.write_text(json.dumps(dict(windows=len(endpoints), scenes=list(scene_scores),
                                         iit_seed=config["seed"], iit=iit_scores,
                                         iit_per_scene=scene_scores, rssm=models), indent=2) + "\n")


if __name__ == "__main__":
    main()
