"""Create a new D-only read-only shadow directory. No subprocess or sensor access."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

TEMPLATE = "b4e44ce4aec518da0ad6d84797dda2e541ddc43f7da35b125e06d319b86299a4"
D_FILES = {
    "manifest.json": "b01719f3e05289ee8eb733ab67649e365cfb57f9149aade69fa81c68590b7564",
    "reference.json": "c2f6f86babdb5d3b3e281b6dee780a4b40f359bd43b4cf9c1f3cf0c242d78fa5",
    "weights/actor.ts": "385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51",
    "weights/bev_sru.ts": "924310130a4694ed8dd514d30d9139acd57162a6c104bf5edf271e30f09c7f1a",
    "weights/bev_sru_cuda.ts": "878579d65aed2cf4a2803676d7f33c81b65dee9942dce0fcc2c5bc82e9c83d94",
    "weights/foothold_predictor.ts": "e80ce5b02478b938e4c57241276ab11e6df717a8ad4182cac15faf0732add3e1",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("Hash mismatch for " + path.name)
    return data


def stage(template, candidate):
    if any(Path.cwd().is_relative_to(p) for p in (template, candidate)):
        raise ValueError("Use a new directory outside both input trees")
    sums = checked(template / "SHA256SUMS", TEMPLATE)
    files = {}
    for line in sums.decode().splitlines():
        pin, name = line.split()
        files[name] = checked(template / name, pin)
    scripts = {"reader.sh", "run.sh", "check.py", "probe.py", "capture.py"}
    if files.keys() != scripts | D_FILES.keys():
        raise ValueError("Unexpected file list")
    models = candidate / "deploy/stepjepa/weights"
    for name, pin in D_FILES.items():
        src = candidate / name if name == "reference.json" else models / Path(name).name
        files[name] = checked(src, pin)

    def edit(name, old, new):
        data = files[name].decode()
        if data.count(old) != 1:
            raise ValueError("Unrecognized template " + name)
        files[name] = data.replace(old, new).encode()

    edit("check.py", "bb76bd5a3dbf77a1f2217ecf4a8a646b907d9284c9b1cc97af46ba4f8b2a3e86",
         "a5acdf7d233aa39dc2fc4076d3dd5fb0f19e176ca17bd9bbd33910ddd06de229")
    edit("check.py", "0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600",
         D_FILES["weights/actor.ts"])
    edit("check.py", '== "B", "Expected candidate B"', '== "D", "Expected candidate D"')
    for name in ("check.py", "run.sh"):
        edit(name, "SITE_B_ODOM_CONFIRMED", "SITE_D_ODOM_CONFIRMED")
    edit("probe.py", "B_ODOM_PROBE_OK", "D_ODOM_PROBE_OK")
    edit("run.sh", "B_ODOM_SHADOW_RECORDED", "D_ODOM_SHADOW_RECORDED")
    for name in scripts:
        if name.endswith(".py"):
            compile(files[name], name, "exec")
    root = Path(tempfile.mkdtemp(prefix="wys-d-odom.", dir=Path.cwd()))
    (root / "weights").mkdir()
    for name, data in files.items():
        (root / name).write_bytes(data)
        if name.endswith(".sh"):
            (root / name).chmod(0o700)
    (root / "SHA256SUMS").write_text("".join(
        f"{digest(files[name])}  {name}\n" for name in sorted(files)))
    return root


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 3:
        sys.exit("Usage: stage_d.py B_0004_SHADOW D_0006_STAGE")
    print(stage(*(Path(p).resolve(strict=True) for p in sys.argv[1:])))
