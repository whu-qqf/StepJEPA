"""Pinned WYS elev_support candidate. No locomotion client or fallback model."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
CHECKPOINT = "bb76bd5a3dbf77a1f2217ecf4a8a646b907d9284c9b1cc97af46ba4f8b2a3e86"
ACTOR = "0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600"
LIVE = [
    "-m",
    "deploy.orin_shadow",
    "--stationary",
    "--device",
    "cuda:0",
    "--depth",
    "/camera/camera/depth/image_rect_raw",
    "--info",
    "/camera/camera/depth/camera_info",
    "--sdk2-interface",
    "enP8p1s0",
    "--seconds",
    "60",
]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(text + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    info = json.loads((HERE / "manifest.json").read_text())
    signature = [
        info[k]
        for k in (
            "method",
            "student_stage",
            "student_iteration",
            "actor_encoding",
            "actor_torchscript_input",
            "student_observation_dim",
            "action_dim",
        )
    ]
    require(
        signature == ["StepJEPA elev_support", 2, 3000, "wys_rel_v1", "raw", 299, 29],
        "Wrong model interface",
    )
    require(info["candidate"] == "B", "Expected candidate B")
    require(info["checkpoint_sha256"] == CHECKPOINT, "Unexpected training checkpoint")
    require(
        digest(HERE / "reference.json") == info["reference_sha256"], "Bad reference"
    )
    required = {"actor.ts", "foothold_predictor.ts", "bev_sru.ts", "bev_sru_cuda.ts"}
    require(set(info["weights"]) == required, "Unexpected runtime files")
    hashes = {name: digest(WEIGHTS / name) for name in sorted(required)}
    require(hashes["actor.ts"] == ACTOR, "Wrong actor")
    for name, sha in hashes.items():
        require(sha == info["weights"][name]["sha256"], "Unexpected SHA256 for " + name)
    return dict(
        candidate=info["candidate"],
        model=signature,
        site_commit=info["site_commit"],
        training_commit=info["training_commit"],
        checkpoint_sha256=CHECKPOINT,
        sha256=hashes,
    )


def compare(actor):
    """Use raw 299-vectors with training-side outputs, including previous actions outside ±10."""
    import torch

    reference = json.loads((HERE / "reference.json").read_text())
    x = torch.tensor(reference["x"], dtype=torch.float32)
    expected = torch.tensor(reference["y"], dtype=torch.float32)
    require(
        x.shape == (4, 299) and expected.shape == (4, 29), "Unexpected reference shapes"
    )
    with torch.inference_mode():
        got = torch.cat([actor(row[None]) for row in x])
        require(bool(torch.isfinite(got).all()), "Non-finite actor output")
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
        return float((got - expected).abs().max())


@contextmanager
def graph():
    """Check publishers visible in this ROS graph. Does not establish physical readiness."""
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node(
        "wys_shadow_graph_check", enable_rosout=False, start_parameter_services=False
    )
    try:

        def check():
            require(rclpy.ok(), "ROS context closed")
            require(node.count_publishers("/lowcmd") == 0, "Visible /lowcmd publisher")

        end = time.monotonic() + 2
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            check()
        require(
            node.count_publishers("/secondary_imu") > 0, "No visible torso IMU source"
        )
        print("Visible /lowcmd publishers = 0, /secondary_imu visible", flush=True)
        yield check
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args):
    offline = args == ["offline"]
    if not offline:
        require(
            os.getenv("SITE_STATIC_CONFIRMED") == "yes",
            "Stationary site confirmation missing",
        )
        require((HERE / "offline.json").is_file(), "Run offline first")
        if args in (["preflight"], ["postflight"]):
            with graph() as check:
                check()
            return
        require(args == LIVE, "Only the fixed 60 s stationary invocation is allowed")

    import numpy as np
    import torch
    from deploy import g1, orin_shadow

    torch.set_num_threads(1)
    runtime = HERE / ("runtime-offline" if offline else "runtime-shadow")
    require(
        Path(g1.__file__).resolve() == runtime / "deploy/g1.py", "Wrong deployment root"
    )
    require(
        Path(orin_shadow.__file__).resolve() == runtime / "deploy/orin_shadow.py",
        "Wrong shadow source",
    )
    require(g1.BUNDLE.resolve() == WEIGHTS, "Unexpected model directory")
    meta = identity()
    meta.update(torch_version=str(torch.__version__))
    if offline:
        cpu = torch.jit.load(str(WEIGHTS / "actor.ts"), map_location="cpu").eval()
        meta["cpu_max_abs"] = compare(cpu)
        print("WYS_ELEV_SUPPORT_CPU_OK", meta["cpu_max_abs"], flush=True)
    else:
        prior = json.loads((HERE / "offline.json").read_text())
        require(
            prior.get("offline_ok") is True
            and all(prior[k] == v for k, v in meta.items()),
            "Offline model or environment mismatch",
        )

    require(torch.cuda.is_available(), "CUDA unavailable")
    policy = g1.Inference("cuda:0", 0)
    require(policy.fast, "Expected FastStepJEPARuntime")
    meta.update(
        device=torch.cuda.get_device_name(0),
        runtime_max_abs=compare(policy.runtime.actor),
    )
    policy.warmup()
    meta["cuda_graph"] = policy.runtime._graph is not None
    if offline:
        state = g1.State(
            g1.rotation([1, 0, 0, 0]),
            np.zeros(3),
            np.zeros(3),
            g1.Q0.copy(),
            np.zeros(29),
        )
        for _ in range(40):
            result = policy.step(np.ones((36, 64), np.float32), state, [0, 0, 0], state)
            require(
                all(np.isfinite(x).all() for x in result.values()),
                "Non-finite CUDA output",
            )
        meta.update(offline_ok=True, synthetic_frames=40)
        save(HERE / "offline.json", meta)
        print(json.dumps(meta), flush=True)
        print("WYS_ELEV_SUPPORT_OFFLINE_OK")
        return

    require(meta["device"] == prior["device"], "CUDA device changed")
    require(Path.cwd().resolve() == runtime, "Unexpected working directory")
    print("LIVE_ACTOR_OK", ACTOR, flush=True)
    from capture import run

    run(HERE, meta, policy, graph)


if __name__ == "__main__":
    main(sys.argv[1:])
