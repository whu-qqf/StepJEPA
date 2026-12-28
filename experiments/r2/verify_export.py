"""Check simulation bundle against its checkpoint and export separate ONNX models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from experiments.bf_b.export_bundle import Actor, BEVInference, verify_actor
from fpm.bev_sru import load_frozen_bev
from fpm.student_symmetry import mirror_actions, mirror_student_observation


def check_onnx(name, eager, script, inputs, outputs, folder):
    path = folder / (name + ".onnx")
    shapes = list(inputs.values())
    samples = tuple(torch.randn(s) for s in shapes)
    torch.onnx.export(
        eager,
        samples,
        str(path),
        input_names=list(inputs),
        output_names=outputs,
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    errors, mirrors = [], []
    for _ in range(32):
        batch = {key: torch.randn(shape) for key, shape in inputs.items()}
        if name == "actor":
            batch["obs"][:, 99:582].clamp_(-1, 1)
            batch["obs"][:, 582:].sigmoid_()
        result = session.run(None, {k: v.numpy() for k, v in batch.items()})
        ref = script(*batch.values())
        for actual, expected in zip(
            result, ref if isinstance(ref, tuple) else (ref,), strict=True
        ):
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-5, atol=1e-5)
            errors.append(float(np.abs(actual - expected.numpy()).max()))
        if name == "actor":
            flipped = mirror_student_observation(batch["obs"], "bev_full")
            other = session.run(None, {"obs": flipped.numpy()})[0]
            mirror = mirror_actions(torch.from_numpy(result[0])).numpy()
            np.testing.assert_array_equal(other, mirror)
            mirrors.append(float(np.abs(other - mirror).max()))
    return dict(
        samples=32,
        max_ort_error=max(errors),
        max_mirror_error=max(mirrors, default=None),
    )


def replay(bundle, out, checks):
    from deploy import g1
    from experiments.bf_b.runtime import StepJEPARuntime

    g1.StepJEPARuntime = StepJEPARuntime
    g1.BUNDLE = bundle
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sample = Path(g1.__file__).parent / "sample"
    config = json.loads((sample / "summary.json").read_text())
    inference = g1.Inference("cpu", config["delay"], fast=False)

    def compare(module, name):
        session = ort.InferenceSession(
            str(out / (name + ".onnx")), opts, providers=["CPUExecutionProvider"]
        )
        record = checks[name]
        record.update(sensor_frames=0, sensor_max=0.0)

        def checked(*args):
            reference = module(*args)
            actual = session.run(
                None,
                {spec.name: x.numpy() for spec, x in zip(session.get_inputs(), args)},
            )
            expected = reference if isinstance(reference, tuple) else (reference,)
            assert len(expected) == len(actual)
            for y, z in zip(expected, actual):
                assert y.shape == z.shape and z.dtype == np.float32
                err = float(np.max(np.abs(y.numpy() - z)))
                assert np.isfinite(err)
                record["sensor_max"] = max(record["sensor_max"], err)
            if name == "actor":
                mx = mirror_student_observation(args[0], "bev_full")
                flipped = session.run(None, {"obs": mx.numpy()})[0]
                np.testing.assert_array_equal(
                    flipped, mirror_actions(torch.from_numpy(actual[0])).numpy()
                )
                torch.testing.assert_close(
                    module(mx), mirror_actions(reference), rtol=0.0, atol=0.0
                )
                record["sensor_mirror_max"] = 0.0
            record["sensor_frames"] += 1
            return reference

        return checked

    for attr, name in [("actor", "actor"), ("reconstructor", "bev_sru")]:
        setattr(
            inference.runtime, attr, compare(getattr(inference.runtime, attr), name)
        )
    with (
        torch.inference_mode(),
        np.load(sample / "rollout.npz", allow_pickle=False) as saved,
    ):
        trace = dict(saved)
        for i, q in enumerate(trace["qpos"]):
            state = g1.State(
                g1.rotation(q[3:7]),
                *[trace[k][i] for k in ("angular", "linear", "q", "dq")],
            )
            command = trace["command"][i] if "command" in trace else config["command"]
            inference.step(trace["metres"][i], state, command)
    for key, record in checks.items():
        if key == "torchscript":
            continue
        print("sensor replay", key, record, flush=True)
        assert (
            record["sensor_frames"] == config["steps"] == 400
            and record["sensor_max"] < 1e-5
        )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for arg in ("bundle", "student", "reconstructor"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(611)
    meta = json.loads((args.bundle / "manifest.json").read_text())
    assert (
        meta["mode"] == "bev_full"
        and meta["equivariant_actor"]
        and not meta["equivariant_fpm"]
    )
    assert (
        set(meta["weights"])
        == {p.name for p in args.bundle.glob("*.ts")}
        == {"actor.ts", "bev_sru.ts"}
    )
    for key in ("student", "reconstructor"):
        assert (
            hashlib.sha256(getattr(args, key).read_bytes()).hexdigest()
            == meta[key + "_sha256"]
        )
    for name, info in meta["weights"].items():
        assert (
            hashlib.sha256((args.bundle / name).read_bytes()).hexdigest()
            == info["sha256"]
        )
    saved = torch.load(args.student, map_location="cpu", weights_only=True)
    actor = Actor(saved["actor_encoding"], True, "bev_full").eval()
    actor.load_state_dict(
        {
            k: v
            for k, v in saved["model"].items()
            if k.startswith(("actor.", "bev_encoder."))
        }
    )
    checks = {"torchscript": verify_actor(args.bundle / "actor.ts", actor, saved)}
    bev = BEVInference(load_frozen_bev(args.reconstructor, "cpu")).eval()
    folder = args.bundle.parent / "onnx_cpu"
    folder.mkdir(exist_ok=True)
    for key, model, inputs, outputs in [
        ("actor", actor, {"obs": (1, 1065)}, ["action"]),
        (
            "bev_sru",
            bev,
            {"coarse": (1, 8, 2, 21, 23), "history": (1, 8, 99)},
            ["height", "support"],
        ),
    ]:
        script = torch.jit.load(
            str(args.bundle / (key + ".ts")), map_location="cpu"
        ).eval()
        checks[key] = check_onnx(key, model, script, inputs, outputs, folder)
    replay(args.bundle, folder, checks)
    print(checks)
    (folder / "checks.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
