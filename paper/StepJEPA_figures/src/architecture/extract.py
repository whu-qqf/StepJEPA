"""Recompute feature activations and run the released foot predictor offline."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

os.chdir(Path(__file__).resolve().parent)
root = Path(os.environ["STEPJEPA_ROOT"])
sys.path.insert(0, str(root / "stepjepa"))
from fpm.bev_sru import load_frozen_bev, project_bev
from fpm.depth_geometry import yaw_quaternion

weights = root / "deploy/stepjepa/weights"
meta = json.loads((weights / "manifest.json").read_text())
files = ["foothold_predictor.ts", "bev_sru_checkpoint.pt", "bev_sru.ts"]
sha = {name: hashlib.sha256((weights / name).read_bytes()).hexdigest() for name in files}
assert all(sha[name] == meta["weights"][name]["sha256"] for name in files)
torch.set_num_threads(2)
model = load_frozen_bev(weights / "bev_sru_checkpoint.pt")
s = np.load("../occlusion/selected.npz")
info = json.loads(Path("../occlusion/validation.json").read_text())
i = 0
assert info["picks"][i]["terrain"] == "stepping_stones"
body = torch.from_numpy(s["state"][i : i + 1])
with torch.inference_mode():
    b = project_bev(
        *[torch.from_numpy(s[key][i : i + 1]) for key in ("depth", "K", "cam_q", "yaw_q", "shift")]
    )
    assert np.array_equal(b.numpy()[0], s["bev"][i])
    hidden = model.encoder(b, body)
    h, supp = model(b, body, last_only=True)
    assert (
        abs(h[0, -1].numpy() - s["pred"][i]).max() < 0.001
        and abs(supp[0, -1].sigmoid().numpy() - s["support"][i]).max() < 0.002
    )
    assert hidden.shape == (1, 8, 64, 21, 23)
    p = body[0, -1]
    # SystemStateCfg uses relative joint positions and speeds. The saved
    # reconstructor stream stores the 29 absolute joint angles and velocities.
    joint_defaults = {
        "hip_pitch": -0.18,
        "knee": 0.40,
        "ankle_pitch": -0.22,
        "elbow": 0.6,
        "shoulder_pitch": 0.2,
        "left_shoulder_roll": 0.2,
        "right_shoulder_roll": -0.2,
    }

    def default(link):
        joint = link.removesuffix("_link")
        return joint_defaults.get(joint, joint_defaults.get(joint.partition("_")[-1], 0))

    links = info["links"]
    zero = torch.tensor([default(link) for link in links[1:]])
    assert zero.count_nonzero() == 12
    fpm_state = torch.cat([p[:9], p[-3:], p[9:38] - zero, p[38:67]])
    assert fpm_state.shape == (70,)
    fp = torch.jit.load(str(weights / files[0]), map_location="cpu").eval()
    feet = fp(fpm_state[None]).reshape(2, 2).numpy()
    # In StepJEPA, the scanner origin is the torso link, aligned to torso yaw.
    pose = s["pose"][i]
    trunk = pose[links.index("torso_link")]
    yaw = yaw_quaternion(torch.from_numpy(trunk[3:])).numpy()

    def rot(q):
        return Rotation.from_quat(np.roll(q, -1))

    xyz = rot(pose[0, 3:]).apply(np.column_stack((feet, np.zeros(2)))) + pose[0, :3]
    ft = rot(yaw).inv().apply(xyz - trunk[:3])[:, :2]
    anchor = np.rint((ft + [0.30, 0.50]) / 0.05).astype(int)
    cells = hidden[0, -1].square().mean(0).sqrt().numpy()
    np.savez_compressed(
        "data.npz",
        depth=s["depth"][i],
        mask=s["mask"][i],
        coarse=s["bev"][i, -1],
        rms=cells,
        pred=s["pred"][i],
        support=s["support"][i],
        reference=s["gt"][i].clip(-1.5, 0.5),
        anchor=anchor,
    )
    record = dict(
        sample=info["picks"][i],
        sha256=sha,
        activation="Final SRU state, root mean square across 64 channels, CPU replay",
        query="Offline TorchScript foothold replay from the final body state",
        feet_body_m=feet.tolist(),
        feet_map_m=ft.tolist(),
        grid_xy=anchor.tolist(),
    )
    Path("provenance.json").write_text(json.dumps(record, indent=2))
    print(anchor, ft, zero)
