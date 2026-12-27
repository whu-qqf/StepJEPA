"""Materialize only the verified redacted profile outside the Git worktree."""

import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "inputs"
REF = "5e44bac5520559c3e7ce0448ed0aefc724f293bb"


def read(name):
    return subprocess.check_output(["git", "show", REF + ":handoff/" + name], cwd=HERE)


if __name__ == "__main__":
    verification = json.loads(
        read("0011-f-control-alignment/files/001-server/verification.json")
    )
    data = read("0002-straight/files/001-server/eval-inputs.json")
    assert hashlib.sha256(data).hexdigest() == verification["attachment_sha256"]
    doc = json.loads(data)
    assert list(doc["profile"]["joints"]) == doc["sdk_names"]
    assert [doc["sdk_names"][i] for i in doc["wys_from_sdk"]] == doc["wys_names"]
    raw = (json.dumps(doc["profile"], indent=2) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == verification["approved_profile_sha256"]
    assert verification["comparisons"] == 232 and not verification["differences"]
    OUT.mkdir(exist_ok=True)
    for key, value in (("profile.json", raw), ("eval-inputs.json", data)):
        path = OUT / key
        if path.exists():
            assert path.read_bytes() == value
        else:
            path.write_bytes(value)
    print(verification["approved_profile_sha256"])
