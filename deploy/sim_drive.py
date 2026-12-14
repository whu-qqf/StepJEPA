"""MuJoCo-only G1 drive experiment. Never used by the read-only Orin package."""

import mujoco as mj
import numpy as np

from .g1 import SDK_NAMES


MODES = ("reference", "limited", "compensated")


class SimDrive:
    """Evaluate all three PD laws on each pre-step state and check the chosen law.

    The model is private to one rollout. Its affine actuator bias is modified
    only in the explicitly selected compensated experiment.
    """

    def __init__(self, m, ids, motors, mode):
        if mode not in MODES:
            raise ValueError("Unknown simulation drive mode")
        self.mode = mode
        self.m = m
        self.motors = motors
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.ranges = m.jnt_range[ids]
        self.kp = m.actuator_gainprm[motors, 0]
        self.kd = -m.actuator_biasprm[motors, 2]
        self.limits = m.actuator_forcerange[motors]
        if not (
            tuple(m.joint(i).name for i in ids) == SDK_NAMES
            and np.array_equal(m.actuator_trnid[motors, 0], ids)
            and np.all(m.actuator_trntype[motors] == mj.mjtTrn.mjTRN_JOINT)
            and np.all(m.actuator_gear[motors, 0] == 1)
            and np.all(m.actuator_dyntype[motors] == mj.mjtDyn.mjDYN_NONE)
            and np.all(m.actuator_gaintype[motors] == mj.mjtGain.mjGAIN_FIXED)
            and np.all(m.actuator_biastype[motors] == mj.mjtBias.mjBIAS_AFFINE)
            and np.all(m.actuator_biasprm[motors, 0] == 0)
            and np.array_equal(m.actuator_biasprm[motors, 1], -self.kp)
            and np.all(self.kp > 0)
            and np.all(self.kd > 0)
            and np.all(m.actuator_forcelimited[motors])
            and np.all(self.limits[:, 0] < 0)
            and np.all(self.limits[:, 1] == -self.limits[:, 0])
            and np.all(m.jnt_limited[ids])
            and not np.any(m.jnt_actfrclimited[ids])
            and not np.any(m.actuator_ctrllimited[motors])
        ):
            raise ValueError("Expected direct G1 affine position servos with symmetric effort limits")

    def prepare(self, raw):
        # Compute once per 20 ms packet. Never change the MuJoCo force limits.
        self.raw = np.asarray(raw, dtype=np.float64)
        if self.raw.shape != (29,) or not np.isfinite(self.raw).all():
            raise ValueError("Invalid raw target")
        self.bounded = np.clip(self.raw, *self.ranges.T)
        self.offset = np.clip(self.kp * (self.raw - self.bounded), *self.limits.T)
        if self.mode == "compensated":
            self.m.actuator_biasprm[self.motors, 0] = self.offset

    def step(self, d, packet):
        expected = self.raw if self.mode == "reference" else self.bounded
        if not np.array_equal(packet, expected):
            raise ValueError("Simulated packet and drive target disagree")
        q, dq = d.qpos[self.q], d.qvel[self.v]
        pd = self.kp * (self.bounded - q) - self.kd * dq
        reference = self.kp * (self.raw - q) - self.kd * dq
        # All three counterfactuals see the same q and dq, even after paths diverge.
        predictions = np.clip(np.stack((reference, pd, pd + self.offset)), *self.limits.T)
        d.ctrl[self.motors] = packet
        mj.mj_step(self.m, d)
        actual = d.qfrc_actuator[self.v]
        selected = predictions[MODES.index(self.mode)]
        if not np.allclose(actual, selected, atol=1e-8, rtol=0):
            raise RuntimeError("Measured simulated effort disagrees with selected PD law")
        return dict(
            drive_q_sdk=q,
            drive_dq_sdk=dq,
            tau_raw_pd=reference,
            tau_reference=predictions[0],
            tau_limited=predictions[1],
            tau_compensated=predictions[2],
            tau_applied=actual,
        )


def drive_summary(arrays, limits):
    """Aggregate 5 ms samples in SDK order. Compare forces after saturation."""
    ref = arrays["tau_reference"]
    result = {
        "samples_per_joint": int(np.prod(ref.shape[:2])),
        "peak_abs_applied_nm": float(np.abs(arrays["tau_applied"]).max()),
        "saturated_joint_ticks": int(np.count_nonzero(np.abs(arrays["tau_applied"]) >= limits[:, 1])),
        "peak_abs_bias_nm": float(np.abs(arrays["bias_nm_sdk"]).max()),
        "bias_limit_joint_frames": int(np.count_nonzero(np.abs(arrays["bias_nm_sdk"]) >= limits[:, 1])),
        "effort_limit_nm_by_joint": dict(zip(SDK_NAMES, limits[:, 1].tolist())),
    }
    for name in ("limited", "compensated"):
        delta = np.abs(arrays["tau_" + name] - ref)
        i, tick, j = np.unravel_index(delta.argmax(), delta.shape)
        result[name + "_vs_reference_same_state"] = dict(
            mismatches_over_1e_6_nm=int(np.count_nonzero(delta > 1e-6)),
            peak_abs_error_nm=float(delta[i, tick, j]),
            peak_location=[int(i), int(tick), SDK_NAMES[j]] if delta.max() > 1e-6 else None,
        )
    return result
