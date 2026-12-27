"""Verify counts and published findings against the raw manifest and episode CSV."""

import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import statistics

root = Path(__file__).resolve().parents[3]
out = root / "evaluation"
batches = {}
for name, n in [("flat", 1872), ("stairs", 1664), ("sparse", 832)]:
    info = json.loads((root / "raw" / name / "meta.json").read_text())
    log = (root / "logs" / (name + ".log")).read_text()
    assert "PASS " + name in log and "[FPM PARITY] passed" in log
    assert "finite=True" in log
    assert len(info.pop("rows")) == n
    assert info["reset_errors"] == info["target_max_error"] == 0
    for key in ("root", "q", "obs"):
        assert "initial pair delta " + key + " 0.0" in log
    batches[name] = dict(
        n=n,
        target_max_error=info["target_max_error"],
        ticks=info["count"],
        reset_errors=info["reset_errors"],
        initial_max_delta=0,
        max_contacts=info.get("max_contact_count"),
    )
with (out / "episodes.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 4368
assert (
    len(
        set(
            tuple(r[k] for k in ("scene", "arm", "delay_ms", "guard", "rep"))
            for r in rows
        )
    )
    == 4368
)
assert sum(int(r["ticks"]) for r in rows) == 12479248
assert sum(r["delay_ms"] == "orin" for r in rows) == 168
assert all(
    int(r["safe_guard"]) <= int(r["safe_speed"]) <= int(r["success"]) for r in rows
)
for key, size in (("joints", 780 * 29), ("summary", 780), ("mapping", 29)):
    with (out / (key + ".csv")).open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == size


def batch(g):
    return [
        r
        for r in rows
        if r["scene"] == "up120"
        and r["arm"] == "E"
        and r["delay_ms"] != "orin"
        and r["guard"] == g
    ]


e = batch("shadow")
assert len(e) == len(batch("strict")) == 40
assert all(float(r["knee_minus_hit_ms"]) > 0 for r in e)
assert statistics.median(float(r["knee_minus_hit_ms"]) for r in e) == 192.5
assert sum(float(r["knee_rate_50ms"]) > 0.90 for r in e) == 32
assert sum(r["first_joint"] == "right_ankle_pitch_joint" for r in e) == 30
assert sum(int(r["early_speed"]) for r in e) == 30
assert sum(int(r["success"]) for r in e) == 16
assert sum(int(r["beyond_stairs"]) for r in e) == 39
assert Counter(r["first_guard"] for r in batch("strict")) == {
    "speed": 38,
    "position+torque": 2,
}
assert all(int(r["latched"]) and not int(r["success"]) for r in batch("strict"))
assert (out / "report.md").exists()
(out / "batches.json").write_text(json.dumps(batches, indent=2) + "\n")
with (out / "SHA256SUMS").open("w") as f:
    for file in sorted(out.iterdir()):
        if file.suffix in (".md", ".csv", ".json"):
            f.write(
                hashlib.sha256(file.read_bytes()).hexdigest() + "  " + file.name + "\n"
            )
print("PASS: 4368 rollouts, 780 matched cells, 22620 joint rows")
