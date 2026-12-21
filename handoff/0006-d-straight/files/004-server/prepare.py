"""Build an isolated D rig candidate. No ROS, DDS, camera or motor invocation."""
from pathlib import Path
import argparse
import re
import io
import zipfile
import hashlib
import json
import os
import subprocess
import tempfile

REV = "1f9270068884f29f5be77202c37b830c37697df0"
OLD = "bba3aa16cb8106d3f61225c50c8cde6197a428fb00b8e8f1a33dba25ea858f0f"
MODEL = "fbcbbdccd8d7c9d04254e447f586aa1bfc64746930ca49ba29e9a416d0803b4c"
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
    hashes = read(args.export / "SHA256SUMS", MODEL)
    catalog = {Path(name): key for key,name in (line.split() for line in hashes.decode().splitlines())}
    if len(catalog) != 17:
        raise ValueError("Unexpected D release")
    payload = {k:read(args.export / k,v) for k,v in catalog.items()}
    model = Path("elev_support")
    cpu = model / "inference_cpu_bundle"
    meta = json.loads(payload[cpu / "manifest.json"])
    if [meta[k] for k in ("actor_encoding","actor_torchscript_input","student_stage",
                          "student_iteration","student_observation_dim","action_dim")] != [
                          "wys_rel_v1","raw",2,3000,299,29]:
        raise ValueError("Expected D elev_support S2")
    if payload[model / "stage2_final.pt"] != payload[cpu / "student_stage2_3000.pt"]:
        raise ValueError("Unexpected D checkpoint")
    frozen = read(site / WEIGHTS / "bev_sru_checkpoint.pt", catalog[cpu / "bev_sru_checkpoint.pt"])
    cuda = read(site / WEIGHTS / "bev_sru_cuda.ts",
                "878579d65aed2cf4a2803676d7f33c81b65dee9942dce0fcc2c5bc82e9c83d94")
    def normalized(data):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {n.split("/",1)[1]: z.read(n) for n in z.namelist()}
        code, = [v for k,v in files.items() if k.endswith(".py")]
        tensors = {k:v for k,v in files.items() if k.startswith("constants/")}
        if len(tensors) != 46:
            raise ValueError("Unexpected BEV constants")
        return re.sub(rb"_mangle_[0-9]+", b"_mangle", code).replace(b'"cuda:0"',b'"cpu"'), tensors
    if normalized(cuda) != normalized(payload[cpu / "bev_sru.ts"]):
        raise ValueError("CUDA BEV program or constants differ")
    ref = read(Path(__file__).with_name("reference.json"), "c2f6f86babdb5d3b3e281b6dee780a4b40f359bd43b4cf9c1f3cf0c242d78fa5")
    data = {n:payload[cpu / n] for n in ("actor.ts","bev_sru.ts","foothold_predictor.ts")}
    data["bev_sru_cuda.ts"] = cuda
    meta["bev_torchscript"]["cuda"] = "bev_sru_cuda.ts"
    meta["weights"] = {n:dict(bytes=len(v),sha256=sha(v)) for n,v in data.items()}
    meta.update(candidate="D",site_commit=REV,training_commit="743e5e71c3880266d42f5b00c4af2e7986ea33eb",
                weight_commit="0bbe01dfd97b8df78de99d909b29d720e4ebfe4a",
                checkpoint="stepjepa/weights/wys_full_dr_sym_straight_3000_3000/elev_support/stage2_final.pt",
                checkpoint_sha256=catalog[model/"stage2_final.pt"],reference_sha256=sha(ref),
                stage2_config_sha256=catalog[model/"config.json"],cuda_bev_source=REV,
                bev_checkpoint_sha256=sha(frozen))
    files = {WEIGHTS / k:v for k,v in data.items()}
    files[WEIGHTS / "manifest.json"] = (json.dumps(meta,indent=2)+"\n").encode()
    files[Path("reference.json")] = ref
    cfg = json.loads(read(args.profile, PROFILE))
    if cfg["duration"] != 0 or cfg["machine"] != 5 or len(cfg["joints"]) != 29:
        raise ValueError("Unexpected profile")
    # Limit the independent trial from ALIGN, including HOLD. Never edit the source.
    cfg["duration"] = 10.0
    files[Path("trial.json")] = (json.dumps(cfg, indent=2) + "\n").encode()
    for name in SOURCES:
        files[Path(name)] = subprocess.check_output(git + ["show", REV + ":" + name])
    files[Path("verify_zero.py")] = read(Path(__file__).with_name("verify_zero.py"), "51ffba465711a7606b66bf220e713ecefabd74b2bbbd24aa08c8c8f7efc937ff")
    root = Path(tempfile.mkdtemp(prefix="wys-d-stage.", dir=Path.cwd()))
    print("D_STAGE_DIR=" + str(root), flush=True)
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
    print("D_BUILD_ONLY_OK", root)


if __name__ == "__main__":
    os.umask(0o077)
    main()
