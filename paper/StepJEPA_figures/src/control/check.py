"""Audit the Fig. 2 replay against the student and the deployed TorchScript actor."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(2)
weights = Path(os.environ["STEPJEPA_ROOT"]) / "deploy/stepjepa/weights"
sample = json.loads(Path("../architecture/provenance.json").read_text())
data = np.load("../architecture/data.npz")
original = np.load("../architecture/selected.npz")
assert (
    int(original["step"][0]) == sample["sample"]["step"]
    and int(original["ids"][0]) == sample["sample"]["env"]
)
manifest = json.loads((weights / "manifest.json").read_text())
for name in ["actor.ts", "student_stage2_1500.pt"]:
    digest = hashlib.sha256((weights / name).read_bytes()).hexdigest()
    assert digest == manifest["weights"][name]["sha256"]
    sample["sha256"][name] = digest
net = torch.jit.load(str(weights / "actor.ts"), map_location="cpu").eval()
trained = torch.load(weights / "student_stage2_1500.pt", weights_only=True, map_location="cpu")
assert (
    trained["iteration"] == 1500 and trained["mode"] == "elev_support" and trained["critic_dim"] == 894
)
d = trained["model"]
feet = torch.tensor(sample["feet_body_m"], dtype=torch.float32)
a = torch.tensor(data["anchor"])
assert torch.equal(
    torch.round((torch.tensor(sample["feet_map_m"]) + torch.tensor([0.3, 0.5])) / 0.05).long(), a
)
dx, dy = torch.meshgrid(torch.arange(-3, 4), torch.arange(-3, 4), indexing="ij")
ix = a[:, 0, None] + dx.flatten()
iy = a[:, 1, None] + dy.flatten()
assert (ix >= 0).all() and (ix < 23).all() and (iy >= 0).all() and (iy < 21).all()
elev = -torch.tensor(data["pred"])[iy, ix] - 0.5
support = torch.tensor(data["support"])[iy, ix]
state = torch.tensor(original["state"][0, -1])
obs = torch.cat([state, torch.cat([feet, elev.clamp(-1, 1)], dim=1).flatten(), support.flatten()])
assert obs.shape == (299,)
torch.testing.assert_close(obs, torch.from_numpy(original["student"][0]), rtol=0, atol=0)
recorded = torch.from_numpy(original["action"][0])
with torch.inference_mode():
    action = net(obs[None])[0]
    ref = obs[None]
    for i in (0, 2, 4, 6):
        ref = torch.nn.functional.linear(ref, d[f"actor.{i}.weight"], d[f"actor.{i}.bias"])
        if i != 6:
            ref = torch.nn.functional.elu(ref)
    torch.testing.assert_close(ref[0], action, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(action, recorded, rtol=1e-5, atol=1e-5)
    assert action.shape == (29,) and action.isfinite().all()
assert all(
    tuple(d[f"actor.{i}.weight"].shape) == shape
    for i, shape in zip((0, 2, 4, 6), [(512, 299), (256, 512), (128, 256), (29, 128)])
)
sample.update(
    figure="Fig. 5, offline student replay on the Fig. 2 sample",
    student_dims=[299, 512, 256, 128, 29],
    critic_dim=894,
    composition="99 state, left (2 xy, 49 transformed heights), right (2 xy, 49 transformed heights), 98 support",
    pose="Observed pose at the input time, not the result of executing the action",
    max_rollout_difference=float((recorded - action).abs().max()),
    max_action_difference=float((ref[0] - action).abs().max()),
    action_mean=recorded.tolist(),
)
Path("provenance.json").write_text(json.dumps(sample, indent=2))
np.savez("replay.npz", observation=obs.numpy(), action=recorded.numpy())
print("TorchScript vs. final checkpoint", sample["max_action_difference"], action)
