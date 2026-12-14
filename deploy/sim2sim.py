"""Closed-loop StepJEPA on the Menagerie G1-29. No Isaac Lab or motor interface."""

import argparse
import json
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from .fetch_g1 import DEFAULT_DIR
from .g1 import DT, K64, NAMES, Q0, Head, Inference, State, rotation


def scene(xml_path, stairs, rise, tread):
    if not xml_path.is_file():
        raise FileNotFoundError(f"{xml_path} missing. Run python -m deploy.fetch_g1")
    tree = ET.parse(xml_path).getroot()
    tree.find("compiler").set("meshdir", str(xml_path.resolve().parent / "assets"))
    world = tree.find("worldbody")
    visual = tree.find("visual")
    if visual is None:
        visual = ET.SubElement(tree, "visual")
    ET.SubElement(visual, "global", offwidth="1440", offheight="440")
    ET.SubElement(visual, "headlight", diffuse=".45 .45 .48", ambient=".45 .45 .48", specular=".2 .2 .2")
    ET.SubElement(world, "light", pos="3 -2 5", dir="-.3 .4 -1", diffuse=".65 .64 .6")
    ET.SubElement(world, "geom", type="plane", size="0 0 .05", rgba=".67 .72 .77 1")
    for i in range(stairs):
        height = (i + 1) * rise
        width = 6 if i == stairs - 1 else tread
        x = 1.2 + i * tread + width / 2
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} 0 {height / 2}",
            size=f"{width / 2} 1.5 {height / 2}",
            rgba=".40 .48 .57 1",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    if (m.nq, m.nv, m.nu) != (36, 35, 29):
        raise ValueError("Expected a free-base G1 with 29 position actuators")
    m.opt.timestep = 0.005
    # Implicit joint drives matching stepjepa/fpm/assets, in policy order.
    armature = np.array(
        [0.010177520] * 3
        + [0.025101925] * 2
        + [0.00721945]
        + [0.010177520] * 2
        + [0.00721945]
        + [0.025101925] * 2
        + [0.003609725] * 2
        + [0.00721945] * 2
        + [0.003609725] * 2
        + [0.00721945] * 2
        + [0.003609725] * 6
        + [0.00425] * 4
    )
    omega = 20 * np.pi
    ids = np.array([m.joint(n).id for n in NAMES])
    motors = np.array([m.actuator(n).id for n in NAMES])
    if not np.array_equal(m.actuator_trnid[motors, 0], ids):
        raise ValueError("Actuator to joint mismatch")
    m.dof_armature[m.jnt_dofadr[ids]] = armature
    m.dof_frictionloss[m.jnt_dofadr[ids]] = 0
    m.actuator_gainprm[motors, 0] = armature * omega**2
    m.actuator_biasprm[motors, 1] = -armature * omega**2
    m.actuator_biasprm[motors, 2] = -4 * omega * armature
    m.actuator_ctrllimited[motors] = False  # joint stops and torque limits remain active
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    d.qpos[2] = 0.78
    d.qpos[m.jnt_qposadr[ids]] = Q0
    d.ctrl[motors] = Q0
    mj.mj_forward(m, d)
    return m, d, ids, motors


class Camera:
    def __init__(self, model):
        self.torso = model.body("torso_link").id
        v, u = np.mgrid[:36, :64]
        rays = np.stack(
            (np.ones_like(u), -(u + 0.5 - K64[0, 2]) / K64[0, 0], -(v + 0.5 - K64[1, 2]) / K64[1, 1]),
            axis=-1,
        ).reshape(-1, 3)
        self.norms = np.linalg.norm(rays, axis=1)
        self.rays = rotation(Head.wxyz).apply(rays / self.norms[:, None])
        self.distance = np.empty(len(rays))
        self.ids = np.empty(len(rays), np.int32)

    def capture(self, m, d):
        rot = d.xmat[self.torso].reshape(3, 3)
        xyz = d.xpos[self.torso] + rot @ Head.xyz
        rays = (self.rays @ rot.T).reshape(-1)
        # Scene primitives and visual robot meshes. Ignore collision proxies.
        kw = dict(
            m=m,
            d=d,
            pnt=xyz,
            vec=rays,
            geomgroup=np.array([1, 0, 1, 0, 0, 0], np.uint8),
            flg_static=True,
            bodyexclude=self.torso,
            geomid=self.ids,
            dist=self.distance,
            nray=len(self.ids),
            cutoff=5.0,
        )
        if "normal" in mj.mj_multiRay.__doc__:
            kw["normal"] = None
        mj.mj_multiRay(**kw)
        z = self.distance / self.norms
        return np.where(z < 0.1, 0.0, np.minimum(z, 2.5)).reshape(36, 64).astype(np.float32)


def run(args):
    torch.set_num_threads(1)
    m, d, ids, motors = scene(args.xml, args.stairs, args.rise, args.tread)
    camera = Camera(m)
    runtime = Inference(args.device, args.delay)
    frames = []
    viewer = None
    if args.viewer:
        from mujoco.viewer import launch_passive

        viewer = launch_passive(m, d)
        viewer.cam.distance = 3
        viewer.cam.azimuth = 110
        viewer.cam.elevation = -16
    reason = "duration"
    try:
        for i in range(round(args.seconds / DT)):
            start = time.perf_counter()
            mj.mj_forward(m, d)
            base = rotation(d.qpos[3:7])
            if not np.isfinite(d.qvel).all() or d.time + 1e-6 < i * DT:
                raise RuntimeError("Simulation diverged or reset")
            if base.as_matrix()[2, 2] < 0.5 or d.qpos[2] < 0.42:
                reason = "fall_guard"
                break
            state = State(
                base,
                d.qvel[3:6],
                base.inv().apply(d.qvel[:3]),
                d.qpos[m.jnt_qposadr[ids]],
                d.qvel[m.jnt_dofadr[ids]],
            )
            depth = camera.capture(m, d)
            tick = time.perf_counter()
            out = runtime.step(depth, state, args.command)
            elapsed = (time.perf_counter() - tick) * 1000
            d.ctrl[motors] = Q0 + 0.25 * out["action"]
            frames.append(
                dict(
                    t=d.time,
                    qpos=d.qpos.copy(),
                    xyz=d.qpos[:3].copy(),
                    inference_ms=elapsed,
                    metres=depth,
                    linear=state.linear,
                    angular=state.angular.copy(),
                    q=state.q,
                    dq=state.dq,
                    **out,
                )
            )
            mj.mj_step(m, d, nstep=round(DT / m.opt.timestep))
            if viewer is not None:
                if not viewer.is_running():
                    reason = "viewer_closed"
                    break
                viewer.cam.lookat[:] = d.qpos[:3]
                viewer.sync()
                time.sleep(max(0, DT + start - time.perf_counter()))
    finally:
        if viewer is not None:
            viewer.close()
    if not frames:
        raise RuntimeError("No valid simulation steps")
    arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "rollout.npz", **arrays)
    summary = dict(
        termination=reason,
        steps=len(frames),
        duration_s=d.time,
        final_xyz_m=d.qpos[:3].tolist(),
        min_z_m=float(arrays["xyz"][:, 2].min()),
        stair_edges_passed_x=int(np.clip(np.ceil((d.qpos[0] - 1.2) / args.tread), 0, args.stairs)),
        command=args.command,
        stairs=args.stairs,
        rise=args.rise,
        tread=args.tread,
        delay=args.delay,
        device=args.device,
        inference_ms_p50_p95=np.percentile(
            arrays["inference_ms"][min(36, len(frames) - 1) :], [50, 95]
        ).tolist(),
    )
    print(json.dumps(summary, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return reason


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path, default=DEFAULT_DIR / "g1.xml")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--command", nargs=3, type=float, default=[0.6, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    p.add_argument("--stairs", type=int, default=0)
    p.add_argument("--rise", type=float, default=0.10)
    p.add_argument("--tread", type=float, default=0.38)
    p.add_argument("--delay", type=int, choices=[0, 1], default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--output", type=Path, default=Path("outputs/sim2sim"))
    args = p.parse_args()
    if args.stairs < 0 or min(args.seconds, args.tread, args.rise) <= 0:
        p.error("Expected positive duration, rise and tread, and nonnegative step count")
    if run(args) == "fall_guard":
        raise SystemExit(2)
