"""Offline measurements for both native G1 traces and MuJoCo runs."""

import json
from pathlib import Path
import numpy as np
from .g1 import SDK_NAMES


def joint_stats(drive, policy):
    q = drive["position"]
    u = drive["target"]
    err = u - q
    tau = (
        drive["kp"] * err
        + drive["kd"] * (drive["dq_target"] - drive["velocity"])
        + drive["tau_ff"]
    )
    metrics = dict(
        speed_peak=np.max(abs(drive["velocity"]), axis=0),
        speed_rms=np.sqrt(np.mean(drive["velocity"] ** 2, axis=0)),
        tracking_error_p95=np.percentile(abs(err), 95, axis=0),
        slew_gap_p95=np.percentile(
            abs(drive["before_rate"] - drive["before_effort"]), 95, axis=0
        ),
        slew_fraction=np.mean(
            abs(drive["before_rate"] - drive["before_effort"]) > 1e-6, axis=0
        ),
        effort_clip_fraction=np.mean(abs(u - drive["before_effort"]) > 1e-6, axis=0),
        pd_peak=np.max(abs(tau), axis=0),
        feedback_effort_peak=np.max(abs(drive["tau_est"]), axis=0),
    )
    if len(policy):
        metrics["angle_clip_fraction"] = np.mean(
            abs(policy["raw"] - policy["clipped"]) > 1e-6, axis=0
        )
    return {
        n: {k: float(v[i]) for k, v in metrics.items()} for i, n in enumerate(SDK_NAMES)
    }


def summarize(drive, policy, x, stop, messages):
    t = drive["sent_ns"] * 1e-9
    latch = np.flatnonzero(drive["zero_latched"])
    tilt = np.rad2deg(
        np.arccos(np.clip(1 - 2 * np.sum(x["qpos"][:, 4:6] ** 2, axis=1), -1, 1))
    )
    events = [
        s
        for s in messages
        if s.startswith(("Measured joint", "Recoverable joint", "Motion limit", "STOP"))
    ]
    on = x["setpoint"][:, 0] > 0
    end_speed = np.linalg.norm(x["linear"][-250:, :2], axis=1).mean()
    yaw = x["angular"][:, 2]
    turn = x["setpoint"][:, 1]
    tracking = []
    for idx in np.split(
        np.arange(len(t)),
        np.flatnonzero(np.any(np.diff(x["setpoint"], axis=0), axis=1)) + 1,
    ):
        if not len(idx):
            continue
        tracking.append(
            dict(
                start_s=float(t[idx[0]]),
                command=x["setpoint"][idx[0]].tolist(),
                vx=float(x["linear"][idx, 0].mean()),
                wz=float(yaw[idx].mean()),
                forward_m=float(x["linear"][idx, 0].sum() * 0.002),
            )
        )
    result = dict(
        duration_s=len(t) * 0.002,
        termination=stop or "duration",
        zero_latch_s=float(t[latch[0]]) if len(latch) else None,
        events=events,
        tilt_deg_max=float(tilt.max()),
        height_min=float(x["qpos"][:, 2].min()),
        final_x=float(x["qpos"][-1, 0]),
        end_speed=float(end_speed),
        mean_forward=float(x["linear"][on, 0].mean()) if on.any() else None,
        yaw_mae=float(abs(yaw[turn != 0] - turn[turn != 0]).mean())
        if (turn != 0).any()
        else None,
        contact_fraction=(x["load"] > 1).mean(axis=0).tolist(),
        segments=tracking,
        joints=joint_stats(drive, policy),
    )
    return result


def plot(d, p, path, extra=None):
    """Overlay sent and sensed curves using actual timestamps, including on Orin."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    reference = int(d["sent_ns"][0])
    t = (d["sent_ns"] - reference) * 1e-9
    tp = (p["answer_ns"] - reference) * 1e-9
    fig = Figure(figsize=(9, 9), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, 1, sharex=True)
    fig.subplots_adjust(hspace=0.21, top=0.90, left=0.115, bottom=0.075, right=0.96)
    fig.suptitle(
        "StepJEPA    /    "
        + ("MuJoCo  ·  " + path.parent.name if extra is not None else "G1 drive trace"),
        x=0.115,
        y=0.975,
        ha="left",
        size=16,
        color="#172738",
        weight="bold",
    )
    blue, orange, green, gray = "#286da6", "#d45b30", "#168179", "#566578"
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c8d0dc")
        ax.tick_params(length=0, labelsize=9, colors=gray, pad=5)
        ax.grid(axis="y", color="#e2e9ed", linewidth=0.6)
        ax.fill_between(
            t,
            0,
            1,
            where=d["zero_latched"].astype(bool),
            transform=ax.get_xaxis_transform(),
            color="#fbebde",
        )
    for j, ax in zip((10, 4, 13), axes[1:4]):
        for field, label, col in [
            ("requested", "Requested", gray),
            ("target", "Sent", blue),
            ("position", "Measured", orange),
        ]:
            ax.plot(t, np.rad2deg(d[field][:, j]), lw=1.15, color=col, label=label)
        ax.set_ylabel(
            {10: "Right ankle", 4: "Left ankle", 13: "Waist roll"}[j] + "\n(deg)",
            color=gray,
        )
    axes[1].legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
    ax = axes[0]
    if len(p):
        ax.step(
            tp,
            p["command"][:, 0],
            where="post",
            color=blue,
            label="Forward request",
            lw=1.3,
        )
        ax.plot(tp, p["linear"][:, 0], color=orange, label="Velocity input", lw=1.2)
    if extra is not None:
        ax.plot(
            t,
            extra["linear"][:, 0],
            color=green,
            lw=0.9,
            ls="--",
            label="Simulated velocity",
        )
        for j, side, col in [(0, "Left", green), (1, "Right", blue)]:
            axes[4].plot(t, extra["load"][:, j], label=side, color=col, lw=0.95)
        axes[4].set_ylabel("Foot load\n(N)", color=gray)
    else:
        for j, side, col in [(4, "Left", green), (10, "Right", blue)]:
            axes[4].plot(t, d["velocity"][:, j], label=side, color=col, lw=0.95)
        axes[4].set_ylabel("Ankle rate\n(rad/s)", color=gray)
    ax.set_ylabel("Forward\n(m/s)", color=gray)
    ax.legend(
        ncol=3, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.01)
    )
    axes[-1].legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    axes[-1].set_xlabel(
        "Time from first drive sample (s)     /     shaded intervals = zero velocity latched"
    )
    axes[-1].set_xlim(0, max(0.01, t[-1]))
    fig.savefig(path)


def render(folder, x, d, config, result):
    """Replay saved qpos, never re-run the policy to make a video."""
    import subprocess
    import cv2
    import mujoco as mj
    from .sim2sim import scene
    from .fetch_g1 import DEFAULT_DIR

    case = config["case"]
    terrain = case["terrain"]
    m, data, *_ = scene(
        DEFAULT_DIR / "g1.xml",
        4 if terrain in ("stairs", "down") else 0,
        0.10,
        0.38,
        stones=terrain == "stones",
        descending=terrain == "down",
    )
    m.vis.global_.offheight = 540
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth = 115
    cam.elevation = -21
    cam.distance = 2.67
    fps = 25
    path = folder / "replay.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x540",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "19",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mj.Renderer(m, 540, 960) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):
        for i in range(0, len(d), 500 // fps):
            data.qpos[:] = x["qpos"][i]
            mj.mj_forward(m, data)
            cam.lookat[:] = [data.qpos[0] + 0.14, data.qpos[1], max(0.78, data.qpos[2])]
            renderer.update_scene(data, camera=cam)
            frame = renderer.render()
            frame[:44] = [19, 37, 54]
            frame[-40:] = [19, 37, 54]
            state = "ZERO LATCH" if d["zero_latched"][i] else "POLICY"
            if i + 500 // fps >= len(d):
                state = result["termination"].upper()
            for y, text in [
                (
                    29,
                    f"MUJOCO   /   {case['name']}     {i * 0.002:06.2f} s    x={data.qpos[0]:+.2f} m    {state}",
                ),
                (
                    525,
                    f"Forward {x['linear'][i, 0]:+.2f} m/s     Ankle pitch L/R {np.degrees(d['position'][i, 4]):+.1f} / {np.degrees(d['position'][i, 10]):+.1f} deg     Foot load {x['load'][i, 0]:.0f} / {x['load'][i, 1]:.0f} N",
                ),
            ]:
                cv2.putText(
                    frame,
                    text,
                    (18, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.63,
                    (246, 249, 252),
                    1,
                    cv2.LINE_AA,
                )
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


def report(path, video=False):
    with np.load(path, allow_pickle=False) as data:
        d, p = data["drive"], data["policy"]
        if not len(d) or tuple(data["sdk_names"]) != SDK_NAMES:
            raise ValueError("Expected a non-empty G1 trace in SDK PR order")
        sim = "config" in data
        x = {k: data[k] for k in ("qpos", "linear", "load")} if sim else None
        plot(d, p, path.with_suffix(".png"), x)
        if video and sim:
            render(
                path.parent,
                x,
                d,
                json.loads(str(data["config"])),
                json.loads(path.with_name("result.json").read_text()),
            )
        if not sim:
            path.with_suffix(".joints.json").write_text(
                json.dumps(joint_stats(d, p), indent=2) + "\n"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    for file in args.files:
        report(file, args.video)
        print(file, flush=True)
