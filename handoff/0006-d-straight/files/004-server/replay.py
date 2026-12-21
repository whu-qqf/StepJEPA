"""Compare CPU and CUDA BEV paths on fixed simulation inputs. No live I/O."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
import torch

ACTOR = "385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51"
SAMPLE = "c82cbdee9900b3bf46cc4d7c26e96f52d9bd50bad1735bb591058134fc52b6c6"


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], check=True)
    sample = args.site / "deploy/sample/rollout.npz"
    need(hashlib.sha256(sample.read_bytes()).hexdigest() == SAMPLE, "Simulation sample")
    sys.path.insert(0, str(root))
    from deploy.g1 import State, Head, rotation, K_CROP, Q0, FastStepJEPARuntime
    from deploy.observations import hiking_depth_np, pack_states_np

    bundle = root / "deploy/stepjepa/weights"
    need(hashlib.sha256((bundle / "actor.ts").read_bytes()).hexdigest() == ACTOR, "Actor")
    torch.set_num_threads(1)
    with np.load(sample, allow_pickle=False) as archive:
        s = dict(archive)
    need(len(s["action"]) == 400, "Frames")
    report = {"frames_per_lag": 400, "atol": 1e-4, "rtol": 1e-4, "actor": ACTOR}
    for lag in (0, 1):
        engines = [FastStepJEPARuntime(bundle, d, depth_delay_frames=lag) for d in ("cpu", "cuda:0")]
        for engine in engines:
            engine.warmup()
        need(engines[1]._graph is not None, "CUDA graph")
        keys = ("action", "height", "support_probability", "feet_body")
        mismatch = dict.fromkeys(keys, 0)
        maxima = dict.fromkeys(keys, 0.)
        for i in range(400):
            b = rotation(s["qpos"][i, 3:7])
            v, w, q, dq = (s[k][i] for k in ("linear", "angular", "q", "dq"))
            previous = s["action"][i-1] if i else np.zeros(29)
            state, fpm = pack_states_np(v, w, b.inv().apply([0, 0, -1]), q, dq, previous,
                                        [.6, 0., 0.], Q0, Q0*0)
            geom = State(b, w, v, q, dq).geometry(Head())
            depth = hiking_depth_np(s["metres"][i])
            cpu, gpu = [e.step(depth, state, fpm, K_CROP, *geom) for e in engines]
            for k in keys:
                x, y = cpu[k], gpu[k]
                need(x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all(), k)
                mismatch[k] += int(not torch.allclose(x, y, rtol=1e-4, atol=1e-4))
                maxima[k] = max(maxima[k], (x-y).abs().max().item())
            same = cpu["actor_observation"].reshape(1, -1)
            need(torch.equal(engines[0].actor(same), engines[1].actor(same)), "Same input actor")
        report[f"lag_{lag}"] = dict(over_tolerance_frames=mismatch, maxabs=maxima,
                                    target_absmax_deg=maxima["action"]*.25*180/np.pi)
    print("D_REPLAY_REPORT", json.dumps(report), flush=True)
    need(all(report[f"lag_{i}"]["over_tolerance_frames"]["action"] == 0 for i in (0, 1)),
         "CPU vs CUDA action mismatch. Keep logs for review.")


if __name__ == "__main__":
    main()
