"""Export the selected Stage 2 checkpoint as simulator-free TorchScript."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn


def load_model_source(source_dir):
    source_dir = source_dir.expanduser().resolve()
    if not (source_dir / "model.py").is_file():
        raise FileNotFoundError(f"Missing BEV-SRU model.py in {source_dir}")
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    repository_root = Path(__file__).resolve().parents[2]
    elevation_source = repository_root / "jepa_elevation"
    if str(elevation_source) not in sys.path:
        sys.path.insert(0, str(elevation_source))
    spec = importlib.util.spec_from_file_location("stepjepa_bev_source", source_dir / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Model


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(299, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 29),
        )

    def forward(self, observation):
        return self.actor(observation)


class BEVInference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, bev, state):
        height, support_logits = self.model(bev, state, last_only=True)
        return height[:, -1].clamp(-1.5, .5), support_logits[:, -1].sigmoid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--reconstructor", type=Path, required=True)
    parser.add_argument("--bev-source", type=Path, required=True,
                        help="Directory containing model.py and external/sadl_source/.")
    parser.add_argument("--foothold-model", type=Path, required=True,
                        help="TorchScript WYS foot predictor used during training.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = parser.parse_args()
    for name in ("student", "reconstructor", "foothold_model"):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"Missing {name.replace('_', ' ')} file: {path}")
    args.output.mkdir(parents=True, exist_ok=True)

    student = torch.load(args.student, map_location="cpu", weights_only=True)
    if student.get("mode") != "elev_support" or student.get("iteration") != 1500:
        raise ValueError("Expected the evaluated elev_support Stage 2 iteration 1500 checkpoint")
    if student.get("critic_dim") != 894:
        raise ValueError(f"Unexpected critic observation size: {student.get('critic_dim')}")
    actor = Actor().eval()
    actor_state = {key: value for key, value in student["model"].items() if key.startswith("actor.")}
    actor.load_state_dict(actor_state, strict=True)
    actor_example = torch.zeros(1, 299)
    actor_script = torch.jit.freeze(torch.jit.trace(actor, actor_example).eval())
    actor_path = args.output / "actor.ts"
    actor_script.save(str(actor_path))

    Model = load_model_source(args.bev_source)
    bev_model = Model(True, warp=True, alignment_weight=.01, sigreg_weight=.0005,
                      unbounded_sigreg=True).eval()
    bev_state = torch.load(args.reconstructor, map_location="cpu", weights_only=True)
    bev_model.load_state_dict(bev_state, strict=True)
    bev_script_module = BEVInference(bev_model).eval()
    bev_example = (torch.zeros(1, 8, 2, 21, 23), torch.zeros(1, 8, 99))
    bev_script = torch.jit.freeze(torch.jit.trace(bev_script_module, bev_example).eval())
    bev_path = args.output / "bev_sru.ts"
    bev_script.save(str(bev_path))

    fpm_path = args.output / "foothold_predictor.ts"
    fpm = torch.jit.load(str(args.foothold_model), map_location="cpu").eval()
    torch.jit.save(fpm, str(fpm_path))

    original_student = args.output / "student_stage2_1500.pt"
    original_reconstructor = args.output / "bev_sru_checkpoint.pt"
    shutil.copy2(args.student, original_student)
    shutil.copy2(args.reconstructor, original_reconstructor)
    files = (actor_path, bev_path, fpm_path, original_student, original_reconstructor)
    manifest = {
        "method": "StepJEPA elev_support",
        "student_stage": 2,
        "student_iteration": 1500,
        "student_observation_dim": 299,
        "action_dim": 29,
        "critic_observation_dim": 894,
        "depth_frames": 8,
        "depth_shape": [18, 32],
        "bev_shape": [2, 21, 23],
        "reconstruction_bounds_m": [-1.5, 0.5],
        "weights": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in files},
        "sources": {
            "student": "evaluated elev_support Stage 2 checkpoint, iteration 1500",
            "reconstructor": "frozen warp-JEPA BEV-SRU checkpoint used by the student",
            "foothold_model": "paired WYS foot predictor TorchScript checkpoint",
            "bev_source": "BEV-SRU model implementation used to export bev_sru.ts",
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported StepJEPA deployment bundle to {args.output.resolve()}", flush=True)
    for path in files:
        print(f"{path.name}: {path.stat().st_size} bytes, sha256={sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
