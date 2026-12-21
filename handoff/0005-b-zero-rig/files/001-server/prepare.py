"""Build an isolated B rig candidate. No ROS, DDS, camera or motor invocation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tempfile

REV = "1f9270068884f29f5be77202c37b830c37697df0"
OLD = "bba3aa16cb8106d3f61225c50c8cde6197a428fb00b8e8f1a33dba25ea858f0f"
MODEL = "bc9282fb868074cc495abf73c644391f471530e4613347d0929e8feccd361141"
PROFILE = "a5139ad53b8c7cc2b74512f7150743f93839a39dff0af2875c30f76c09966e08"
WEIGHTS = Path("deploy/stepjepa/weights")
SOURCES = [
    "deploy/" + s + ".py" for s in (
        "__init__ calibration control errors fetch_g1 g1 joystick monitor observations "
        "orin_shadow rig rig_trace sdk2_state shared_sensors stand velocity vision "
        "stepjepa/__init__ stepjepa/runtime stepjepa/fast_runtime"
    ).split()
] + ["deploy/" + s for s in (
    "sdk2/CMakeLists.txt sdk2/state.cpp sdk2/state.hpp sdk2/drive.hpp sdk2/motion.cpp "
    "run_orin_rig.sh realsense_g1.yaml G1_RIG_zh.md"
).split()] + ["stepjepa/tests/sdk2_drive.cpp", "stepjepa/tests/test_rig.py"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    if sha(data) != pin:
        raise ValueError("Unexpected digest for " + path.name)
    return data


def main():
    parser = argparse.ArgumentParser()
    for field in ("site", "export", "profile", "sdk"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    site = args.site.resolve(strict=True)
    sdk = args.sdk.resolve(strict=True)
    if not (sdk / "include/unitree/idl/hg/LowState_.hpp").is_file():
        raise ValueError("Missing local SDK2 HG headers")
    if any(Path.cwd().is_relative_to(p.resolve()) for p in (site, args.export, sdk)):
        raise ValueError("Run from a separate private parent directory")
    git = ["git", "--no-optional-locks", "-C", str(site)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"]).decode().strip() != REV:
        raise ValueError("Wrong deployment commit")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "deploy"], check=True)
    read(site / WEIGHTS / "actor.ts", OLD)
    manifest = read(args.export / "manifest.json", MODEL)
    meta = json.loads(manifest)
    files = {WEIGHTS / "manifest.json": manifest,
             Path("reference.json"): read(args.export / "reference.json", meta["reference_sha256"])}
    for name, entry in meta["weights"].items():
        files[WEIGHTS / name] = read(args.export / "weights" / name, entry["sha256"])
    cfg = json.loads(read(args.profile, PROFILE))
    if cfg["duration"] != 0 or cfg["machine"] != 5 or len(cfg["joints"]) != 29:
        raise ValueError("Unexpected profile")
    # Limit the independent trial from ALIGN, including HOLD. Never edit the source.
    cfg["duration"] = 10.0
    files[Path("trial.json")] = (json.dumps(cfg, indent=2) + "\n").encode()
    for name in SOURCES:
        files[Path(name)] = subprocess.check_output(git + ["show", REV + ":" + name])
    files[Path("verify_zero.py")] = Path(__file__).with_name("verify_zero.py").read_bytes()
    root = Path(tempfile.mkdtemp(prefix="wys-b-zero.", dir=Path.cwd()))
    print("B_STAGE_DIR=" + str(root), flush=True)
    for name, data in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    build = root / "outputs/rig"
    subprocess.run(["cmake", "-S", str(root / "deploy/sdk2"), "-B", str(build),
                    "-DSDK2_ROOT=" + str(sdk), "-DSTEPJEPA_MOTION=ON",
                    "-DCMAKE_BUILD_TYPE=Release"], check=True)
    targets = ["stepjepa_drive_test", "stepjepa_state", "stepjepa_motion"]
    subprocess.run(["cmake", "--build", str(build), "-j2", "--target", *targets], check=True)
    for target in targets:
        path = build / target
        files[path.relative_to(root)] = path.read_bytes()
    (root / "SHA256SUMS").write_text("".join(f"{sha(v)}  {k}\n" for k,v in files.items()))
    read(site / WEIGHTS / "actor.ts", OLD)
    print("B_BUILD_ONLY_OK", root)


if __name__ == "__main__":
    os.umask(0o077)
    main()
