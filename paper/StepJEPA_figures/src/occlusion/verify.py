import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

root = Path(os.environ["STEPJEPA_ROOT"])
sys.path.insert(0, str(root / "stepjepa"))
from fpm.bev_sru import load_frozen_bev, project_bev

torch.set_num_threads(3)
weights = root / "deploy/stepjepa/weights/bev_sru_checkpoint.pt"
m = load_frozen_bev(weights)
s = np.load("selected.npz")
session = json.loads(Path("session.json").read_text())
g = np.load("geometry.npz")
assert np.all(s["mask"].sum((1, 2)) == 288) and not np.any(s["depth"] * s["mask"][:, None])
assert (s["age"] >= 36).all()
with torch.inference_mode():
    bev = project_bev(*[torch.from_numpy(s[k]) for k in ("depth", "K", "cam_q", "yaw_q", "shift")])
    delta = abs(bev.numpy() - s["bev"])
    print("reprojection", delta.max(), np.count_nonzero(delta > 1e-4))
    h, sup = m(torch.from_numpy(s["bev"]), torch.from_numpy(s["state"]), last_only=True)
    dh = abs(h[:, -1].numpy() - s["pred"])
    ds = abs(sup[:, -1].sigmoid().numpy() - s["support"])
    print("CPU parity height and support", dh.max(), ds.max())
    # Compare CPU and simulator backends at the reporting precision of this plate.
    gt = s["gt"].clip(-1.5, 0.5)
    cpu = (abs(h[:, -1].numpy() - gt).mean((1, 2)) * 100).round(1)
    gpu = (abs(s["pred"] - gt).mean((1, 2)) * 100).round(1)
    assert np.array_equal(cpu, gpu) and np.array_equal(
        sup[:, -1].sigmoid().numpy() >= 0.5, s["support"] >= 0.5
    )
    assert delta.max() == 0
session["reconstructor_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
session.update(
    max_reprojection_delta=float(delta.max()),
    max_height_delta=float(dh.max()),
    max_support_delta=float(ds.max()),
)
for i, pick in enumerate(session["picks"]):
    x, y = np.meshgrid(np.arange(-6, 17) * 0.05, np.arange(-10, 11) * 0.05)
    pts = np.c_[x.ravel(), y.ravel(), np.full(x.size, 2.0)]
    mesh = trimesh.Trimesh(g["v%d" % i], g["f%d" % i], process=False)
    hits, ix, _ = mesh.ray.intersects_location(
        pts, np.tile([0.0, 0.0, -1.0], (len(pts), 1)), multiple_hits=False
    )
    err = abs(s["gt"][i].ravel()[ix] - hits[:, 2])
    assert len(ix) == 483 and err.max() < 0.001, (len(ix), err.max())
    ref = s["gt"][i].clip(-1.5, 0.5)
    assert np.isfinite(ref).all()
    pick.update(
        mae_cm=float(abs(ref - s["pred"][i]).mean() * 100),
        visible_count=int(s["bev"][i, -1, 1].sum()),
        max_mesh_error_m=float(err.max()),
    )
    print(pick)
Path("validation.json").write_text(json.dumps(session, indent=2))
