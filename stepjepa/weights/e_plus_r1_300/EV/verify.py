"""Offline EV artifact and numerical parity checks. Requires numpy and onnxruntime."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, filename = line.split("  ", 1)
    if hashlib.sha256((root / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Hash mismatch for {filename}")

spec = json.loads((root / "manifest.json").read_text())
options = ort.SessionOptions()
options.intra_op_num_threads = 1
with np.load(root / "replay_cases.npz", allow_pickle=False) as cases:
    for name, model in spec["interface"].items():
        path = root / "onnx_cpu" / (name + ".onnx")
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for kind, ports in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
            if {p.name: p.shape for p in ports} != model[kind] or any(p.type != "tensor(float)" for p in ports):
                raise ValueError(f"Unexpected {kind} for {name}")
        errors = []
        for i in range(6):
            inputs = {key: cases[key][i] for key in model["inputs"]}
            outputs = session.run(list(model["outputs"]), inputs)
            for key, actual in zip(model["outputs"], outputs):
                reference = cases[key][i]
                np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=0, equal_nan=False)
                errors.append(float(np.max(np.abs(actual - reference))))
        print(f"{name} PASS, max absolute error {max(errors):.8g}")
