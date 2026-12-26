"""Build a local BEV plan if requested, then compare native replay to identical inputs."""

from pathlib import Path
import argparse
import hashlib
import json
import platform
import subprocess
import numpy as np

FIELDS = {
    "coarse": 966,
    "feet_body": 4,
    "height": 483,
    "support_probability": 483,
    "actor_observation": 299,
    "action": 29,
}
RECORD = np.dtype([("ms", "<f8"), ("values", "<f4", (sum(FIELDS.values()),))])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(root):
    meta = json.loads((root / "native.json").read_text())
    fixtures = root / "fixtures"
    ref = json.loads((fixtures / "reference.json").read_text())
    if (
        meta["format"] != "stepjepa-wys-rel-v1-ort17"
        or ref["frames"] != 400
        or ref["native_sha256"] != digest(root / "native.json")
    ):
        raise ValueError("Bundle/reference mismatch")
    for stem in ["actor", "foothold_predictor", "bev_sru"]:
        if digest(root / (stem + ".onnx")) != meta["models"][stem]["sha256"]:
            raise ValueError(f"Model checksum: {stem}")
    for key, cols in [("frames", 767), ("ref0", 2264), ("ref1", 2264)]:
        name = key + ".f32"
        p = fixtures / name
        if p.stat().st_size != 400 * cols * 4 or digest(p) != ref["files"][name]:
            raise ValueError(f"Fixture mismatch: {name}")
    return ref


def compare(root, data):
    rows = np.fromfile(data, dtype=RECORD).reshape(2, 400)
    if not np.isfinite(rows["ms"]).all() or not (rows["ms"] > 0).all():
        raise ValueError("Bad timing")
    results = {}
    for delay, trial in enumerate(rows):
        ref = np.fromfile(root / "fixtures" / f"ref{delay}.f32", dtype="<f4").reshape(
            400, -1
        )
        x = trial["values"]
        if not (np.isfinite(x).all() and np.isfinite(ref).all()):
            raise ValueError("Nonfinite output")
        case = dict(
            timing_ms=dict(
                zip(
                    ["p50", "p95", "p99", "max"],
                    np.percentile(trial["ms"], [50, 95, 99, 100]).tolist(),
                )
            ),
            over_20ms=int(sum(trial["ms"] > 20)),
            fields={},
        )
        col = 0
        for name, width in FIELDS.items():
            section = slice(col, col + width)
            err = abs(x[:, section] - ref[:, section])
            bad = (err > (1e-4 + 1e-4 * abs(ref[:, section]))).any(axis=1)
            idx = np.flatnonzero(bad)
            case["fields"][name] = dict(
                max_abs=float(err.max()),
                over=int(len(idx)),
                first=int(idx[0]) if len(idx) else None,
            )
            col += width
        case["max_virtual_target_diff_deg"] = float(
            np.rad2deg(0.25 * case["fields"]["action"]["max_abs"])
        )
        case["pass"] = not any(v["over"] for v in case["fields"].values())
        results[str(delay)] = case
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("binary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--backend", choices=["cpu", "fp32", "fp16"], default="cpu")
    ap.add_argument("--trtexec", default="trtexec")
    args = ap.parse_args()
    root, out = args.bundle.resolve(), args.output.resolve()
    ref = validate(root)
    out.mkdir(parents=True, exist_ok=False)
    data = out / "replay.bin"
    binary = args.binary.resolve(strict=True)
    cmd = [str(binary), str(root), str(root / "fixtures/frames.f32"), str(data)]
    report = dict(
        backend=args.backend,
        platform=platform.machine(),
        frames_per_delay=400,
        runtime_sha256=digest(binary),
        native_sha256=ref["native_sha256"],
        atol=1e-4,
        rtol=1e-4,
    )
    if args.backend != "cpu":
        plan = out / "bev.plan"
        build = [
            args.trtexec,
            "--onnx=" + str(root / "bev_sru.onnx"),
            "--saveEngine=" + str(plan),
            "--skipInference",
            "--noTF32",
        ]
        if args.backend == "fp16":
            build.append("--fp16")
        with (out / "build.log").open("xb") as log:
            subprocess.run(build, stdout=log, stderr=subprocess.STDOUT, check=True)
        report["plan_sha256"] = digest(plan)
        cmd.append(str(plan))
    subprocess.run(cmd, check=True)
    report["cases"] = compare(root, data)
    report["pass"] = all(x["pass"] for x in report["cases"].values())
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "report.json").write_text(text + "\n")
    print(text)
    if not report["pass"]:
        raise SystemExit("Numerical mismatch, see report.json")
    print("NATIVE_REPLAY_OK", args.backend)


if __name__ == "__main__":
    main()
