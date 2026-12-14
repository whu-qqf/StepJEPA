"""Replay the clear history and locate the footholds recorded by the student."""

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
files = ["bev_sru_checkpoint.pt"]
sha = {name: hashlib.sha256((weights / name).read_bytes()).hexdigest() for name in files}
assert all(sha[name] == meta["weights"][name]["sha256"] for name in files)
torch.set_num_threads(2)
model = load_frozen_bev(weights / "bev_sru_checkpoint.pt")
s = np.load("selected.npz")
info = json.loads(Path("session.json").read_text())
i = 0
assert info["picks"][i]["terrain"] == "stepping_stones"
assert info["depth_occlusion_percent"] == 0 and not s["mask"].any()
assert s["depth"].shape == (1, 8, 18, 32)
pick = info["picks"][i]
assert (pick["env"], pick["step"], pick["depth_lag"]) == (s["ids"][i], s["step"][i], s["lag"][i])
assert s["age"][i] >= max(info["offsets"]) + pick["depth_lag"]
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
    # Each 51-D foot vector starts with the FPM output used online, followed
    # by the 49 heights. Re-estimating it from nominal joints can shift a cell.
    links = info["links"]
    feet = s["student"][i, 99:201].reshape(2, 51)[:, :2]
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
        coarse=s["bev"][i, -1],
        rms=cells,
        pred=s["pred"][i],
        support=s["support"][i],
        reference=s["gt"][i].clip(-1.5, 0.5),
        anchor=anchor,
    )
    record = dict(
        sample=pick,
        rollout_seed=info["seed"],
        terrain_seed=info["terrain_seed"],
        depth_occlusion_percent=info["depth_occlusion_percent"],
        depth_steps=[pick["step"] - pick["depth_lag"] - offset for offset in info["offsets"]],
        visible_cells=int(s["bev"][i, -1, 1].sum()),
        sha256=sha,
        activation="Final SRU state, root mean square across 64 channels, CPU replay",
        query="FPM coordinates recorded in the online student observation",
        feet_body_m=feet.tolist(),
        feet_map_m=ft.tolist(),
        grid_xy=anchor.tolist(),
    )
    Path("provenance.json").write_text(json.dumps(record, indent=2))
    print("Recorded foothold anchors", anchor, "map coordinates", ft)
