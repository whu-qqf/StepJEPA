"""Export the selected Stage 2 checkpoint as simulator-free TorchScript."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Actor(nn.Module):
    def __init__(self, encoding="raw", equivariant=False, mode="elev_support"):
        super().__init__()
        if encoding not in ("raw", "wys_rel_v1"):
            raise ValueError(f"Unknown actor encoding: {encoding!r}")
        self.mode = mode
        self.width = 1065 if mode == "bev_full" else 299
        self.encoding = encoding
        self.equivariant = equivariant
        if equivariant:
            from fpm.student_symmetry import ActorMirror
            self.mirror = ActorMirror(mode, self.width)
        if encoding == "wys_rel_v1":
            from deploy.g1 import Q0

            self.register_buffer("q0", torch.tensor(Q0), persistent=False)
        from fpm.guidewalk_policy import GuideWalkActorCritic
        policy = GuideWalkActorCritic(mode, self.width, 894, 29)
        self.actor = policy.actor
        if mode == "bev_full":
            self.bev_encoder = policy.bev_encoder

    def predict(self, encoded):
        if self.mode == "bev_full":
            bev = encoded[:, 99:].reshape(-1, 2, 21, 23)
            encoded = torch.cat((encoded[:, :99], self.bev_encoder(bev)), dim=-1)
        return self.actor(encoded)

    def encode(self, observation):
        # Both runtimes send raw state. Encode only the actor's copy, using
        # nominal G1 joint positions and zero default joint velocities.
        if self.encoding == "wys_rel_v1":
            observation = torch.cat((
                observation[..., :3], observation[..., 3:6] * 0.2,
                observation[..., 6:9], observation[..., 9:38] - self.q0,
                observation[..., 38:67] * 0.05, observation[..., 67:96].clamp(-10, 10),
                observation[..., 96:],
            ), dim=-1)
        return observation

    def forward(self, observation):
        encoded = self.encode(observation)
        raw = self.predict(encoded)
        if not self.equivariant:
            return raw
        return .5 * (raw + self.mirror.actions(self.predict(self.mirror.student(encoded))))


@torch.no_grad()
def verify_foothold(path, base):
    from fpm.student_symmetry import EquivariantFoothold, mirror_fpm_state, mirror_feet
    script = torch.jit.load(str(path), map_location="cpu").eval()
    eq = EquivariantFoothold(base).eval()
    g = torch.Generator().manual_seed(611)
    x = torch.randn(64, 70, generator=g)
    torch.testing.assert_close(script(x), eq(x), atol=1e-5, rtol=0)
    torch.testing.assert_close(script(mirror_fpm_state(x)), mirror_feet(script(x)), atol=1e-6, rtol=0)
    q = torch.zeros(1, 70); q[:, 0] = .2; q[:, 9] = .2
    y = script(q).reshape(2, 2)
    if abs(float(y[0, 0] - y[1, 0])) >= 1e-6 or abs(float(y[:, 1].sum())) >= 1e-6:
        raise ValueError("Equivariant foothold Q0 probe failed")
    return {"max_python_error": float((script(x)-eq(x)).abs().max()), "max_mirror_error": float((script(mirror_fpm_state(x))-mirror_feet(script(x))).abs().max())}


@torch.no_grad()
def verify_actor(path, actor, student):
    from fpm.guidewalk_policy import GuideWalkActorCritic
    from fpm.student_symmetry import mirror_actions, mirror_student_observation

    policy = GuideWalkActorCritic(actor.mode, actor.width, 894, 29, equivariant_actor=True).eval()
    policy.load_state_dict(student["model"], strict=True)
    script = torch.jit.load(str(path), map_location="cpu").eval()
    generator = torch.Generator().manual_seed(611)
    parity = symmetry = 0.
    for n in (1, 64):
        x = torch.randn(n, actor.width, generator=generator)
        y = script(x)
        ref = policy.mean({"student": actor.encode(x)})
        mirrored = script(mirror_student_observation(x, actor.mode))
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=0.)
        torch.testing.assert_close(mirrored, mirror_actions(y), atol=1e-6, rtol=0.)
        parity = max(parity, (y-ref).abs().max().item())
        symmetry = max(symmetry, (mirrored-mirror_actions(y)).abs().max().item())
    if actor.mode == "bev_full" and (parity >= 1e-6 or symmetry != 0):
        raise ValueError((parity, symmetry))
    if parity >= 1e-5 or symmetry >= 1e-6:
        raise ValueError((parity, symmetry))
    return {"max_python_error": parity, "max_mirror_error": symmetry}


class BEVInference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, bev, state):
        height, support_logits = self.model(bev, state, last_only=True)
        return height[:, -1].clamp(-1.5, .5), support_logits[:, -1].sigmoid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--reconstructor", type=Path, required=True)
    parser.add_argument("--foothold-model", type=Path,
                        help="TorchScript WYS foot predictor used during training.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "weights")
    parser.add_argument("--cuda-device", default="cuda:0",
                        help="CUDA device used to trace the CUDA-specific BEV artifact.")
    args = parser.parse_args()
    for name in ("student", "reconstructor"):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"Missing {name.replace('_', ' ')} file: {path}")
    args.output.mkdir(parents=True, exist_ok=True)

    student = torch.load(args.student, map_location="cpu", weights_only=True)
    stage = student.get("stage")
    iteration = student.get("iteration")
    mode = student.get("mode")
    if mode == "elev_support" and not (args.foothold_model and args.foothold_model.is_file()):
        parser.error("elev_support requires --foothold-model")
    if mode == "bev_full" and (student.get("equivariant_fpm") or args.foothold_model):
        parser.error("bev_full excludes a foothold predictor")
    if mode not in ("elev_support", "bev_full") or stage != 2 or not isinstance(iteration, int) or iteration < 1:
        raise ValueError("Expected an elev_support or bev_full Stage 2 checkpoint with a positive iteration")
    if student.get("critic_dim") != 894:
        raise ValueError(f"Unexpected critic observation size: {student.get('critic_dim')}")
    repository = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repository))
    sys.path.insert(0, str(repository / "stepjepa"))
    equivariant = bool(student.get("equivariant_actor", False))
    actor = Actor(student.get("actor_encoding", "raw"), equivariant, mode).eval()
    actor_state = {key: value for key, value in student["model"].items() if key.startswith(("actor.", "bev_encoder."))}
    actor.load_state_dict(actor_state, strict=True)
    actor_example = torch.zeros(1, actor.width)
    actor_script = torch.jit.freeze(torch.jit.trace(actor, actor_example).eval())
    actor_path = args.output / "actor.ts"
    actor_script.save(str(actor_path))

    checks = verify_actor(actor_path, actor, student) if equivariant else None
    if checks:
        print("Actor verification", checks, flush=True)
    from fpm.bev_sru import load_frozen_bev

    bev_path = args.output / "bev_sru.ts"
    bev_model = load_frozen_bev(args.reconstructor, "cpu")
    bev_script_module = BEVInference(bev_model).eval()
    bev_example = (torch.zeros(1, 8, 2, 21, 23), torch.zeros(1, 8, 99))
    bev_script = torch.jit.freeze(torch.jit.trace(bev_script_module, bev_example).eval())
    bev_script.save(str(bev_path))

    cuda_bev_path = None
    if mode == "elev_support" and torch.cuda.is_available():
        cuda_device = torch.device(args.cuda_device)
        if cuda_device.type != "cuda":
            parser.error("--cuda-device must name a CUDA device")
        cuda_model = load_frozen_bev(args.reconstructor, cuda_device)
        cuda_script_module = BEVInference(cuda_model).eval()
        cuda_example = (torch.zeros(1, 8, 2, 21, 23, device=cuda_device),
                        torch.zeros(1, 8, 99, device=cuda_device))
        cuda_script = torch.jit.freeze(torch.jit.trace(cuda_script_module, cuda_example).eval())
        cuda_bev_path = args.output / "bev_sru_cuda.ts"
        cuda_script.save(str(cuda_bev_path))

    files = [actor_path, bev_path]
    fpm_checks = None
    if mode == "elev_support":
        fpm_path = args.output / "foothold_predictor.ts"
        fpm = torch.jit.load(str(args.foothold_model), map_location="cpu").eval()
        if bool(student.get("equivariant_fpm", False)):
            from fpm.student_symmetry import EquivariantFoothold
            fpm = EquivariantFoothold(fpm).eval()
        torch.jit.save(torch.jit.freeze(torch.jit.trace(fpm, torch.zeros(1, 70)).eval()), str(fpm_path))
        if bool(student.get("equivariant_fpm", False)):
            fpm_checks = verify_foothold(fpm_path, torch.jit.load(str(args.foothold_model), map_location="cpu").eval())

        original_student = args.output / f"student_stage{stage}_{iteration}.pt"
        original_reconstructor = args.output / "bev_sru_checkpoint.pt"
        if args.student.resolve() != original_student.resolve():
            shutil.copy2(args.student, original_student)
        if args.reconstructor.resolve() != original_reconstructor.resolve():
            shutil.copy2(args.reconstructor, original_reconstructor)
        files.extend([fpm_path, original_student, original_reconstructor])
    if cuda_bev_path is not None:
        files.append(cuda_bev_path)
    manifest = {
        "method": f"StepJEPA {mode}",
        "mode": mode,
        "student_stage": stage,
        "student_iteration": iteration,
        "student_observation_dim": actor.width,
        "actor_encoding": actor.encoding,
        "equivariant_actor": equivariant,
        "actor_verification": checks,
        "equivariant_fpm": bool(student.get("equivariant_fpm", False)),
        "foothold_verification": fpm_checks,
        "actor_torchscript_input": "raw",
        "action_dim": 29,
        "critic_observation_dim": 894,
        "depth_frames": 8,
        "depth_shape": [18, 32],
        "bev_shape": [2, 21, 23],
        "bev_torchscript": {
            "cpu": bev_path.name,
            "cuda": cuda_bev_path.name if cuda_bev_path is not None else None,
        },
        "reconstruction_bounds_m": [-1.5, 0.5],
        "weights": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in files},
        "sources": {
            "student": f"{mode} Stage 2 checkpoint, iteration {iteration}",
            "reconstructor": "frozen warp-JEPA BEV-SRU checkpoint used by the student",
            "foothold_model": "paired WYS foot predictor TorchScript checkpoint",
            "bev_source": "BEV-SRU inference implementation bundled with StepJEPA",
        },
    }
    if mode == "bev_full":
        del manifest["sources"]["foothold_model"]
        manifest["student_sha256"] = sha256(args.student)
        manifest["reconstructor_sha256"] = sha256(args.reconstructor)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported StepJEPA deployment bundle to {args.output.resolve()}", flush=True)
    for path in files:
        print(f"{path.name}: {path.stat().st_size} bytes, sha256={sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
