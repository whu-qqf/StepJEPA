"""Stage a separate odometry-only copy of the pinned 0003 read-only bundle."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

PIN = "b65f038c67228ddf3252033470a9d916c00fef6624790326bbd6bd8b9b960133"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def edit(path, *changes):
    text = path.read_text()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected {path.name} pattern {before!r}")
        text = text.replace(before, after)
    path.write_text(text)


def stage(source):
    sums = (source / "SHA256SUMS").read_bytes()
    if sha(sums) != PIN:
        raise ValueError("Expected B shadow 9210272")
    assets = {}
    for line in sums.decode().splitlines():
        expected, name = line.split()
        data = (source / name).read_bytes()
        if sha(data) != expected:
            raise ValueError("Hash mismatch " + name)
        assets[name] = data
    assets["probe.py"] = Path(__file__).with_name("probe.py").read_bytes()
    root = Path(tempfile.mkdtemp(prefix="wys-b-odom.", dir=Path.cwd()))
    (root / "weights").mkdir()
    for name, data in assets.items():
        (root / name).write_bytes(data)
        if name.endswith(".sh"):
            (root / name).chmod(0o700)
    edit(root / "run.sh",
         ("deploy/realsense_g1.yaml |", "deploy/realsense_g1.yaml deploy/head_g1_builtin.json |"),
         ("--seconds 60", "--head deploy/head_g1_builtin.json --odom /dog_odom --pelvis-frame robot_center --seconds 60"),
         ("SITE_STATIC_CONFIRMED", "SITE_B_ODOM_CONFIRMED"),
         ("WYS_SHADOW_RECORDED", "B_ODOM_SHADOW_RECORDED"))
    edit(root / "check.py",
         ('    "--stationary",\n', ''),
         ('    "--seconds",', '''    "--head", "deploy/head_g1_builtin.json",
    "--odom", "/dog_odom", "--pelvis-frame", "robot_center",
    "--seconds",'''),
         ("SITE_STATIC_CONFIRMED", "SITE_B_ODOM_CONFIRMED"),
         ('        print("Visible /lowcmd', '''        require(node.count_publishers("/dog_odom") == 1, "Expected one odometry publisher")
        print("Visible /lowcmd'''),
         ('        yield check', '''        def guard():
            check()
            require(node.count_publishers("/dog_odom") == 1, "Odometry source changed")
        yield guard'''),
         ('    if offline:\n        state =', '''    require(meta["cuda_graph"], "Expected CUDA graph")
    if offline:
        from probe import exercise
        meta["odom_probe"] = exercise(policy)
        state ='''),
         ('    require(meta["device"] == prior', '''    require(prior["odom_probe"]["ok"], "Missing odometry smoke")
    require(meta["device"] == prior'''))
    edit(root / "capture.py",
         ('velocity_source="forced_zero"', 'velocity_source="/dog_odom", child_frame="robot_center"'),
         ('odometry_tested=False', 'odometry_requested=True, dynamic_accuracy_tested=False'),
         ('            "linear": 3,', '            "linear": 3,\n            "odom": 3,'),
         ('            "aligned_s",', '            "aligned_s",\n            "odom_host_s",\n            "odom_header_s",'),
         ('''                command_and_velocity_zero=all(
                    not np.any(x)
                    for x in (a["linear"], obs[:, :3], obs[:, 96:99], fp[:, :3])
                ),''', '''                zero_command=not np.any(obs[:, 96:99]),
                odom_match=bool(np.array_equal(a["odom"], a["linear"])
                                and np.array_equal(a["odom"], obs[:, :3])),
                odom_host_unique=int(np.unique(a["odom_host_s"]).size),
                odom_header_unique=int(np.unique(a["odom_header_s"]).size),
                odom_callback_age_ms=percentile((a["aligned_s"] - a["odom_host_s"]) * 1000),
                odom_speed_mps=percentile(np.linalg.norm(a["odom"], axis=1)),
                odom_exact_zero=int((a["odom"] == 0).all(axis=1).sum()),
                odom_near_zero=int((np.linalg.norm(a["odom"], axis=1) < 0.01).sum()),'''),
         ('"command_and_velocity_zero",', '"zero_command", "odom_match",'),
         ('                    and not self.errors', '''                    and not self.errors
                    and summary["odom_host_unique"] > 1
                    and bool((np.diff(a["odom_host_s"]) >= 0).all())'''),
         ('                summary["shadow_pass"] =', '''                left = raw[:, g1.NAMES.index("left_ankle_pitch_joint")]
                mask = left > np.rad2deg(0.5236)
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                summary.update(left_above_upper=int(mask.sum()),
                               left_longest_frames=int((edges[1::2]-edges[::2]).max(initial=0)),
                               left_above_90=int((left > 90).sum()))
                summary["shadow_pass"] ='''),
         ('        self.guard = guard', '''        self.guard = guard
        # Retain exactly the sample returned to SharedSamples, without a second read.
        read = reader.read_odom

        def remember():
            self.packet = read()
            return self.packet

        reader.read_odom = remember'''),
         ('''        if not stationary or estimator is not None:
            raise ValueError("Stationary only")''', '''        if stationary or estimator is not None or pelvis_frame != "robot_center":
            raise ValueError("Only live robot_center odometry allowed")'''),
         ('            if "Motion detected" in str(exc):', '            if self.recording or "Motion detected" in str(exc):'),
         ('        if self.recording:\n            a, n =', '''        state = values[1]
        if not all(np.isfinite(x).all() for x in (state.linear, state.dq, state.angular,
                                                   self.packet.host_mono, self.packet.recv)):
            raise ValueError("Nonfinite state or odometry")
        if np.max(abs(state.dq)) > 0.3 or np.linalg.norm(state.angular) > 0.15:
            raise RuntimeError("Motion detected during static odometry trial")
        if self.recording:
            a, n ='''),
         ('            a["loop_s"][n],', '''            a["odom"][n] = self.packet.linear
            a["odom_host_s"][n] = self.packet.host_mono
            a["odom_header_s"][n] = self.packet.recv
            a["loop_s"][n],'''),
         ('self.aligned(clock(), True, "pelvis")', 'self.aligned(clock(), False, "robot_center")'),
         ('stationary=True, seconds=SECONDS, pelvis_frame="pelvis"', 'stationary=False, seconds=SECONDS, pelvis_frame="robot_center"'),
         ('odom_topic=""', 'odom_topic="/dog_odom"'))
    for name in assets:
        if name.endswith(".py"):
            compile((root / name).read_bytes(), name, "exec")
    (root / "SHA256SUMS").write_text("".join(
        f"{sha((root / name).read_bytes())}  {name}\n" for name in sorted(assets)))
    return root


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) != 2:
        sys.exit("Use stage.py PATH_TO_0003_PACKAGE in a private directory outside git")
    print(stage(Path(sys.argv[1]).resolve(strict=True)))
