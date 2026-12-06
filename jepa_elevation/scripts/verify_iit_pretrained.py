"""Verify the released IIT TorchScript against its upstream Python model."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = root / "external/sensors2heightmap-isaaclab_source"
    sys.path[:0] = [str(source / "train"), str(source)]
    from terrain_reconstruction_mlp import build_terrain_reconstructor

    artifact = source / "example_policy/go2/concurrent_se_vision/reconstructor/l2_relief_w3.ts"
    extra = {"config.json": ""}
    scripted = torch.jit.load(str(artifact), map_location=args.device, _extra_files=extra).eval()
    metadata = json.loads(extra["config.json"])
    config = dict(proprio_dim=150, depth_channels=5, heightmap_size=(11, 11),
                  sensor="lidar", context_crop=(2, 2), embed_dim=128,
                  proprio_hidden_dim=256, recurrent_hidden_dim=192,
                  refinement_context_channels=32, refinement_base_channels=32,
                  frame_channels=16, token_grid_size=(15, 15))
    model = build_terrain_reconstructor(config).to(args.device).eval()
    model.load_state_dict({k.removeprefix("model."): v for k, v in scripted.state_dict().items()}, strict=True)
    constants = scripted.code_with_constants[1]
    std, mean = float(constants.c0), float(constants.c1)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    hidden_ts = torch.zeros(1, 1, 192, device=args.device)
    hidden_py = hidden_ts.clone()
    errors, hidden_errors = [], []
    with torch.inference_mode():
        for step in range(32):
            sensor = torch.randn(1, 5, 30, 30, device=args.device)
            proprio = torch.randn(1, 150, device=args.device)
            if step % 8 == 0:
                hidden_ts.zero_()
                hidden_py.zero_()
            expected, hidden_ts = scripted(sensor, proprio, hidden_ts)
            actual = model(sensor[:, None], proprio[:, None], hidden_py)
            hidden_py = actual.hidden_state
            heights = (actual.refined_heightmap.flatten() * std + mean).clamp(-1, 1)
            errors.append(float((expected - heights).abs().max()))
            hidden_errors.append(float((hidden_ts - hidden_py).abs().max()))
    report = dict(source_commit="496830427454b224619d41795559043c610c036c",
                  artifact=str(artifact.relative_to(root)), device=args.device,
                  strict_state_dict=True, sequential_steps=32, reset_every=8,
                  model_config=config, normalization=dict(mean=mean, std=std),
                  max_output_abs_error_m=max(errors), max_hidden_abs_error=max(hidden_errors),
                  passed=max(errors) < 1e-5 and max(hidden_errors) < 1e-5,
                  limitation="Random-input inference parity only; not terrain accuracy or simulation evaluation.")
    out = root / "artifacts/iit_native"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parity_{args.device.replace(':', '_')}.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "released_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Upstream model and released artifact differ")
    # The exporter omits collection error settings. Keep their absence explicit;
    # native evaluation will use the upstream sensor constructor's defaults.
    dataset_metadata = {
        "sensor": metadata["sensor"], "sensor_model": metadata["sensor_model"],
        "robot": metadata["robot"], "sensor_mount": metadata["lidar"]["mount"],
        "sensor_errors": {}, "proprio_history": metadata["proprio"]["history"],
        "proprio_joint_names": metadata["proprio"]["joint_names"],
        "proprio_default_joint_pos": metadata["proprio"]["default_joint_pos"],
        "heightmap": metadata["heightmap"], "step_dt": metadata["step_dt"],
        "lidar_grid": metadata["lidar"]["grid"],
        "lidar_message_period": metadata["lidar"]["message_period"],
        "sensor_cfg": metadata["provenance"]["sensor_cfg"],
        "policy_md5": metadata["provenance"]["policy_md5"],
    }
    # Save CPU tensors so the artifact is independent of the verification GPU.
    torch.save({
        "model_config": config,
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "target_normalization": {"mean": mean, "std": std},
        "dataset_metadata": dataset_metadata,
        "step_on_message": metadata["step_on_message"],
        "lidar_window": metadata["lidar_window"],
        "derived_artifact": {
            "source": str(artifact.relative_to(root)), "parity": report,
            "missing_original_metadata": ["sensor_errors", "commands"],
            "sensor_errors_behavior": "upstream constructor defaults",
            "note": "Recovered from released TorchScript; not the original training checkpoint.",
        },
    }, out / "l2_relief_w3_derived.pt")


if __name__ == "__main__":
    main()
