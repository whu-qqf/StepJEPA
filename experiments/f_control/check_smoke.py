"""Check original e12d974 vs disabled emulation, plus active smoke."""

import json
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
stats = {}
for name in ("base", "off", "on"):
    path = root / "smoke" / name
    checkpoint = torch.load(
        path / "stage2_final.pt", map_location="cpu", weights_only=True
    )
    weights = checkpoint["model"]
    assert all(torch.isfinite(v).all() for v in weights.values())
    rows = list(map(json.loads, (path / "training.jsonl").read_text().splitlines()))
    assert [r["iteration"] for r in rows] == list(range(6))
    assert all(
        r.get("sym_probe_mse", 0.0) == 0.0 and r.get("sym_loss", 0.0) == 0.0
        for r in rows
    )
    reset = list(
        map(json.loads, (path / "delay_diagnostics.jsonl").read_text().splitlines())
    )
    assert reset and not any(x["reset_queue_errors"] for x in reset)
    json.dumps(rows, allow_nan=False)
    metrics = [
        {
            k: v
            for k, v in r.items()
            if k not in ("iteration_seconds", "cuda_peak_allocated_gib")
        }
        for r in rows
    ]
    if name == "base":
        original, reference = weights, metrics
    elif name == "off":
        assert weights.keys() == original.keys() and all(
            torch.equal(v, original[k]) for k, v in weights.items()
        )
        assert reference == metrics
    stats[name] = dict(
        tensors=len(weights),
        epochs=[r["actual_ppo_epochs"] for r in rows[1:]],
        seconds_mean_first4=np.mean([r["iteration_seconds"] for r in rows[1:5]]),
        peak_gib=max(r["cuda_peak_allocated_gib"] for r in rows[1:]),
        kl=[r["approx_kl"] for r in rows[1:]],
        reset_errors=0,
        sym_probe_mse=0,
    )
assert "[FIELD PHYSX PASS]" in (root / "logs/smoke_on.log").read_text()
report = json.dumps(stats, indent=2, allow_nan=False)
print(report)
(root / "evaluation/smoke.json").write_text(report + "\n")
