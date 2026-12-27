"""MuJoCo case grid and read-only validation for resuming F1 evaluations."""

import csv
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

SCENES = ["stand"] + [
    f"{mode}_{speed:.2f}"
    for mode in ("straight", "stop")
    for speed in (0.18, 0.30, 0.50, 0.60)
]
MODELS = ["E0"] + [f"F1_{i}" for i in range(100, 501, 100)]
CASES = tuple(product(MODELS, SCENES, (0, 4, 6, 8, 14), ("shadow", "strict")))


def complete(folder):
    csv_path = folder / "mujoco.csv"
    if not csv_path.is_file():
        return False
    hashes = {}
    for model in MODELS:
        bundle = folder / model / "sim_bundle"
        digest = hashlib.sha256((bundle / "actor.ts").read_bytes()).hexdigest()
        manifest = json.loads((bundle / "manifest.json").read_text())
        if digest != manifest["weights"]["actor.ts"]["sha256"]:
            raise ValueError(f"Bundle checksum mismatch for {model}")
        hashes[model] = digest

    remaining = set(CASES)
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                return False
            try:
                key = (row["arm"], row["scene"], int(row["delay_ms"]), row["guard"])
                remaining.remove(key)
                if row["actor_sha"] != hashes[row["arm"]]:
                    return False
                if (row["dt_ms"], row["depth_ms"]) != ("2", "20"):
                    return False
            except (KeyError, ValueError):
                return False
    return not remaining


if __name__ == "__main__":
    if not complete(Path(sys.argv[1])):
        sys.exit(2)
    print("MuJoCo verified: 540 unique cases, 90 per model, all actor SHA256 matched")
