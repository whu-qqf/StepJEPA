"""Qualify smoke or verify the live prefix / completed checkpoints before evaluation."""

import hashlib, json, sys, os
from pathlib import Path
import torch

D = Path(os.environ["D"])
ck = Path(os.environ["CK"])
folder = D / sys.argv[1]
end = int(sys.argv[2])
smoke = folder.name.startswith("smoke")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def series(file):
    rows = [
        json.loads(l)
        for l in (folder / (file + ".jsonl")).read_text().splitlines()
        if l
    ]
    json.dumps(rows, allow_nan=False)
    return [r for r in rows if r["iteration"] <= end]


assert digest(ck) == "ab460d5a82f85aeefb7d1f243d3490f9e7ea95546c4cb3332c77b85fbf62f347"
a, b = map(read, [ck.parent / "config.json", folder / "config.json"])
skip = {
    "save_interval",
    "teacher",
    "reconstructor",
    "warm_start_stage2",
    "stage2_iterations",
    "stage2_restart_after",
}
for k in a.keys() - skip:
    assert a[k] == b[k], k
for k in ("teacher", "reconstructor"):
    assert digest(Path(a[k])) == digest(Path(b[k]))
assert b["warm_start_stage2"] == str(ck) and b["save_interval"] == 100
assert b["stage2_iterations"] == (5 if smoke else 500) and b[
    "stage2_restart_after"
] == (2 if smoke else 0)
assert (
    all(
        b[k]
        for k in (
            "field_plant_pd",
            "deployment_actuator_emulation",
            "field_position",
            "field_rate",
            "field_effort",
        )
    )
    and not b["field_envelope"]
)
assert read(folder / "layout_warm_start.json") == read(
    ck.parent / "layout_warm_start.json"
)
rows = series("training")
assert [r["iteration"] for r in rows] == list(range(end + 1))
assert all(
    r["stage"] == 2 and r.get("sym_loss", 0) == 0 and r.get("sym_probe_mse", 0) == 0
    for r in rows
)
assert all(
    0.1 <= r["action_std"] <= 0.2
    and r["gradient_norm"] > 0
    and 1 <= r["actual_ppo_epochs"] <= 5
    for r in rows[1:]
)
expected = [i for i in range(1, end + 1) if i <= 20 or i % 10 == 0]
for file in ("delay_diagnostics", "joint_speed_diagnostics", "field"):
    data = series(file)
    assert [x["iteration"] for x in data if x["stage"] == 2] == expected
    if file == "delay_diagnostics":
        assert not any(x["reset_queue_errors"] for x in data)
    if file == "joint_speed_diagnostics":
        weights = json.loads(
            (ck.parent / "joint_speed_diagnostics.jsonl").read_text().splitlines()[-1]
        )["reward_weights"]
        assert all(x["reward_weights"] == weights for x in data)
    if file == "field":
        assert all(x["sym_probe_mse"] == 0 for x in data)
        assert sum(x["ticks"] for x in data) == end * 96
log = (D / "logs" / (folder.name + ".log")).read_text(errors="replace")
for token in (
    "Loaded " + str(ck) + " with action_std=0.150000",
    "[FPM PARITY] passed",
    "[ONLINE ALIGNMENT CHECK]",
    "[F1 frozen PASS] Teacher FPM BEV " + str(end),
):
    assert token in log, token
assert log.count("[F1 PD readback]") == 2
if smoke:
    assert "[FIELD PHYSX PASS] envs 1024" in log
if smoke or end == 500:
    for i in [5] if smoke else range(100, 501, 100):
        p = folder / ("stage2_final.pt" if smoke else f"stage2_{i}.pt")
        saved = torch.load(p, map_location="cpu", weights_only=True)
        assert (
            saved["iteration"] == i and saved["stage"] == 2 and saved["field_plant_pd"]
        )
        assert all(torch.isfinite(v).all() for v in saved["model"].values())
        print(p, digest(p))
    final = torch.load(
        folder / "stage2_final.pt", map_location="cpu", weights_only=True
    )
    assert all(torch.equal(v, final["model"][k]) for k, v in saved["model"].items())
print(folder.name, end, "PASS", rows[-1])
