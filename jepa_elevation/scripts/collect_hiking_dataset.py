"""Collect fresh Hiking camera scenes and audit them before publishing splits."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WYS = Path("/workspace/watch_your_step")
WYS_TERRAINS = (
    "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
    "hf_pyramid_slope", "hf_pyramid_slope_inv", "flat", "stepping_stones", "pit",
    "ood_pallets", "ood_wave", "ood_obs", "ood_rand", "ood_concentric_gaps",
)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--record_reward", action="store_true")
    parser.add_argument("--reuse-training", type=Path, help="Reuse audited train and validation runs from this collection.")
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[611])
    parser.add_argument("--test-terrains", nargs="+", choices=("slope", "stairs", "boxes"),
                        default=["slope", "stairs"])
    parser.add_argument("--all-wys-terrains", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    plan = {"train": [411, 412], "val": [511], "test": args.test_seeds}
    if len(set(args.test_seeds)) != len(args.test_seeds) or set(args.test_seeds) & {411, 412, 511}:
        parser.error("Test seeds must be distinct and disjoint from training and validation.")
    args.output.mkdir(parents=True, exist_ok=False)
    terrains = {"train": ("slope", "stairs"), "val": ("slope", "stairs"), "test": args.test_terrains}
    if args.all_wys_terrains:
        terrains = dict.fromkeys(plan, WYS_TERRAINS)
    splits = {split: [f"{terrain}_s{seed}" for seed in seeds for terrain in terrains[split]]
              for split, seeds in plan.items()}
    spec = dict(version=2, status="collecting", runs=splits, observation_protocol="hiking_depth_v1",
                protocol="whole runs, disjoint terrain generator seeds and mesh hashes; Hiking crop, blur, self-occlusion and delayed history",
                num_envs=4, steps_per_run=500)
    write_json(args.output / "splits.json", spec)
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4",
               PYTHONPATH=f"{WYS}/vendor/rsl_rl_3_3_0:{WYS}")
    for split, seeds in plan.items():
        for seed in seeds:
            for terrain in terrains[split]:
                name = f"{terrain}_s{seed}"
                directory = args.output / name
                if args.reuse_training and split != "test":
                    source = (args.reuse_training / name).resolve(strict=True)
                    directory.symlink_to(source, target_is_directory=True)
                    continue
                command = [str(WYS / ".venv/bin/python"), "scripts/collect_depth.py", "--headless",
                    "--device", args.device, "--camera_config", "hiking",
                           *(["--terrain-key", terrain] if args.all_wys_terrains else ["--terrain", terrain]),
                    "--motion", "policy", "--seed", str(seed), "--steps", "500", "--num_envs", "4",
                    "--shard_steps", "100", "--output", str(directory), "--checkpoint",
                    "logs/rsl_rl/g1_fpm/2026-10-30_20-48-01_official_full_resume_8192/model_30000.pt"]
                if args.record_reward:
                    command.append("--record_reward")
                write_json(args.output / "status.json", dict(status="running", phase="collection", split=split, run=name, command=command, pid=os.getpid()))
                print(f"Collect {split}/{name}", flush=True)
                with (args.output / f"{name}.log").open("w") as log:
                    subprocess.run(command, cwd=WYS, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                with (args.output / f"{name}_audit.log").open("w") as log:
                    subprocess.run([sys.executable, str(WYS / "scripts/audit_depth_dataset.py"), str(directory)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                    subprocess.run([sys.executable, str(ROOT / "scripts/audit_hiking_camera.py"), str(directory)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                print(f"Passed {name}", flush=True)
    spec["status"] = "complete"
    write_json(args.output / "splits.json", spec)
    write_json(args.output / "status.json", dict(status="complete", phase="collection_complete",
                                                frames=2000 * sum(map(len, splits.values()))))


if __name__ == "__main__":
    main()
