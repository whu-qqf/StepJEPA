"""E-only ONNX adapter. Loading this module does not open any devices."""
import ctypes as ct
import json
import os
from pathlib import Path
import weakref

import numpy as np

from .verify import digest, validate

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "bundle"
E_NATIVE = "701765cb8ff23d81e1592dc33063230559aeeb4487ffc3192ddfb6486040e849"


def check_bundle():
    ref = validate(BUNDLE)
    source = ROOT / "source_manifest.json"
    meta = json.loads((BUNDLE / "native.json").read_text())
    if ref["native_sha256"] != E_NATIVE or digest(source) != meta["source_manifest_sha256"]:
        raise ValueError("Expected E elev_support native bundle")
    weights = json.loads(source.read_text())["weights"]
    for name, model in meta["models"].items():
        if weights[name + ".ts"]["sha256"] != model["source_sha256"]:
            raise ValueError("Wrong model source " + name)
    if digest(ROOT / "stage2_final.pt") != weights["student_stage2_3000.pt"]["sha256"]:
        raise ValueError("Wrong E Stage 2 checkpoint")


def artifacts(run):
    check_bundle()
    report = run / "result/report.json"
    info = json.loads(report.read_text())
    backend = info["backend"]
    if (backend not in ("cpu", "fp32") or info["pass"] is not True
            or info["native_sha256"] != E_NATIVE or info["frames_per_delay"] != 400
            or not all(info["cases"][i]["pass"] for i in ("0", "1"))):
        raise ValueError("Missing successful E replay")
    files = [report, run / "build/libstepjepa_e.so", ROOT / "SHA256SUMS"]
    if backend == "fp32":
        plan = run / "result/bev.plan"
        if digest(plan) != info["plan_sha256"]:
            raise ValueError("Engine changed since replay")
        files.append(plan)
    return dict(backend=backend, native=E_NATIVE, hashes={p.name: digest(p) for p in files})


class Runtime:
    """One native history per instance. CPU is available for offline tests only."""

    def __init__(self, run, delay):
        if delay not in (0, 1):
            raise ValueError("Invalid depth delay")
        self.delay = delay
        self._last_depth = None
        self.identity = artifacts(run)
        plan = os.fsencode(run / "result/bev.plan") if self.identity["backend"] == "fp32" else b""
        lib = self.lib = ct.CDLL(str(run / "build/libstepjepa_e.so"))
        lib.sj_open.argtypes = [ct.c_char_p, ct.c_int, ct.c_char_p]
        lib.sj_open.restype = ct.c_void_p
        lib.sj_reset.argtypes = [ct.c_void_p, ct.c_int]
        lib.sj_reset.restype = ct.c_int
        lib.sj_step.argtypes = [ct.c_void_p] * 3
        lib.sj_step.restype = ct.c_int
        lib.sj_close.argtypes = [ct.c_void_p]
        lib.sj_close.restype = None
        self.handle = lib.sj_open(os.fsencode(BUNDLE), delay, plan)
        if not self.handle:
            raise RuntimeError("Cannot open native E runtime")
        self.close = weakref.finalize(self, lib.sj_close, self.handle)

    def reset(self):
        self._last_depth = None
        if not self.close.alive or self.lib.sj_reset(self.handle, self.delay):
            raise RuntimeError("E runtime reset failed")

    def warmup(self, steps):
        x = np.fromfile(BUNDLE / "fixtures/frames.f32", dtype="<f4", count=767)
        self.reset()
        for _ in range(steps):
            self.step_raw(x)
        self.reset()

    def step_raw(self, frame):
        x = np.ascontiguousarray(frame, dtype=np.float32)
        if x.shape != (767,) or not np.isfinite(x).all():
            raise ValueError("Invalid E frame")
        y = np.empty(2264, dtype=np.float32)
        if not self.close.alive or self.lib.sj_step(self.handle, x.ctypes.data, y.ctypes.data):
            raise RuntimeError("E native inference failed")
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite E output")
        return y

    def step(self, depth, actor, fpm, K, q, t, affine):
        fields = (depth, actor, fpm, K, q, t, affine)
        if tuple(map(np.shape, fields)) != ((18, 32), (99,), (70,), (3, 3), (4,), (3,), (2, 3)):
            raise ValueError("E input shape mismatch")
        y = self.step_raw(np.concatenate([np.ravel(a) for a in fields], dtype=np.float32))
        feet = y[966:970].reshape(2, 2)
        selected = depth
        if self.delay:
            if self._last_depth is not None:
                selected = self._last_depth
            self._last_depth = depth.copy()
        return dict(depth=selected, coarse=y[:966].reshape(2, 21, 23), feet_body=feet,
                    feet_map=feet @ affine[:, :2].T + affine[:, 2],
                    height=y[970:1453].reshape(21, 23),
                    support_probability=y[1453:1936].reshape(21, 23),
                    actor_observation=y[1936:2235], action=y[2235:])


def checked_run():
    path = os.environ.get("STEPJEPA_E_RUN")
    if not path:
        raise RuntimeError("Set STEPJEPA_E_RUN to the verified local fp32 directory")
    run = Path(path).resolve(strict=True)
    if run.parent != ROOT / "outputs" or not Path(path).is_absolute():
        raise ValueError("Expected an absolute run path in this checkout's outputs/")
    identity = artifacts(run)
    if identity["backend"] != "fp32" or json.loads((run / "receipt.json").read_text()) != identity:
        raise RuntimeError("Live inference requires matching E FP32 integration checks")
    return run


def live_runtime(device, delay):
    if str(device) != "cuda:0" or delay != 0:
        raise ValueError("E live path requires cuda:0 and zero added depth delay")
    runtime = Runtime(checked_run(), delay)
    print("E elev_support 3000 / ORT + TRT FP32 / native", E_NATIVE, flush=True)
    return runtime


if __name__ == "__main__":
    print("E_FP32_PREFLIGHT_OK", checked_run())
