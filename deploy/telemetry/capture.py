"""Only host buffers are copied. No Torch device access in a producer."""

import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from .store import ENV, Session, attach, sha

D = {
    "actor.ts": "385282596ec75deff9f68b937366c6e54078c89361a60b4766b62de70ccabf51",
    "bev_sru.ts": "924310130a4694ed8dd514d30d9139acd57162a6c104bf5edf271e30f09c7f1a",
    "bev_sru_cuda.ts": "878579d65aed2cf4a2803676d7f33c81b65dee9942dce0fcc2c5bc82e9c83d94",
    "foothold_predictor.ts": "e80ce5b02478b938e4c57241276ab11e6df717a8ad4182cac15faf0732add3e1",
}


def verify_bundle(path):
    for name, digest in D.items():
        if sha((path / name).read_bytes()) != digest:
            raise ValueError("D weight mismatch " + name)


def metadata(bundle, device, config, wire, head, programs, fixture=False):
    import torch
    import cv2
    import scipy
    from ..g1 import WYS_FROM_SDK, SDK_NAMES, Q0

    verify_bundle(bundle)
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        p = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True
        )
        return p.stdout.strip() if not p.returncode else None

    files = list(root.glob("deploy/**/*.py")) + list(root.glob("deploy/sdk2/*.*"))
    return dict(
        fixture=fixture,
        commit=git("rev-parse", "HEAD"),
        diff=git("diff", "HEAD", "--stat"),
        files={str(p.relative_to(root)): sha(p.read_bytes()) for p in files},
        executables={p.name: sha(p.read_bytes()) for p in programs},
        model=D,
        cpu=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        opencv=cv2.__version__,
        scipy=scipy.__version__,
        backend=device,
        delay=0,
        config=config,
        wire=wire.decode(),
        head=head,
        sdk=list(SDK_NAMES),
        wys_from_sdk=WYS_FROM_SDK.tolist(),
        sdk_from_wys=np.argsort(WYS_FROM_SDK).tolist(),
        q0_wys=Q0.tolist(),
        scale=0.25,
        units="rad, rad/s, Nm, m, m/s; host monotonic ns; shot/recv/host monotonic s; ROS stamps separate",
        axes="pelvis FLU, IMU wxyz, camera FLU to torso, feet xy body/map; odom reference unknown",
        external_support=None,
        foot_load=None,
        motor_receipt_ns=None,
    )


def encode(x, q0):
    y = x.copy()
    y[3:6] *= 0.2
    y[9:38] -= q0
    y[38:67] *= 0.05
    y[67:96] = np.clip(y[67:96], -10, 10)
    return y


class Capture:
    def __init__(self, rings):
        from ..g1 import Q0

        self.q0 = Q0
        self.rings = rings
        self.epoch = self.seq = self.selected = 0

    def event(self, kind, detail=b""):
        if isinstance(detail, str):
            detail = detail.encode()
        self.rings["event"].emit(dict(seq=self.seq, kind=kind.encode(), detail=detail))

    def reset(self):
        self.epoch += 1
        self.event("reset", str(self.epoch))

    def begin(self, packet):
        self.seq = int(packet.split()[1])
        self.event("request", packet)

    def decision(self, phase, axes, command, raw, clipped):
        from ..joystick import Sticks

        active = raw is not None
        self.rings["decision"].emit(
            dict(
                seq=self.seq,
                phase=phase,
                axes=axes,
                processed=Sticks(*map(float, axes)).command(),
                command=command,
                active=active,
                raw=raw if active else np.nan,
                clipped=clipped if active else np.nan,
                mask=(raw != clipped) if active else False,
            )
        )

    def model(
        self,
        age,
        start,
        state,
        fpm,
        fpm_input,
        depth,
        intrinsic,
        rotation,
        translation,
        affine,
        states,
        coarse,
        height,
        support,
        feet_body,
        feet_map,
        valid,
        actor,
        action,
    ):
        self.rings["model"].emit(
            dict(
                seq=self.seq,
                selected=self.selected,
                epoch=self.epoch,
                age=age,
                start=start,
                state=state,
                fpm=fpm,
                fpm_input=fpm_input,
                depth=depth,
                intrinsic=intrinsic,
                rotation=rotation,
                translation=translation,
                affine=affine,
                states=states,
                coarse=coarse,
                height=height,
                support=support,
                feet_body=feet_body,
                feet_map=feet_map,
                valid=valid,
                actor=actor,
                encoded=encode(actor, self.q0),
                action=action,
            )
        )


def bridge(role):
    if ENV not in os.environ:
        return None
    return attach(
        os.environ[ENV],
        dict(
            camera=["camera", "camera_cdr", "camera_log"],
            robot=["robot", "odom", "bridge"],
            torso=["torso_raw", "torso"],
        )[role],
    )


def start(args, cfg, wire, head, bin_dir):
    from ..g1 import BUNDLE

    if args.no_bridge or args.velocity_model or args.stand_dir or not args.allow_policy:
        raise ValueError("D telemetry requires single-policy SDK2 bridge + odometry")
    meta = metadata(
        BUNDLE,
        "cuda:0",
        cfg,
        wire,
        head,
        [bin_dir / k for k in ("stepjepa_motion", "stepjepa_state")],
    )
    meta.update(
        zero_only=args.zero_only,
        odom=args.odom,
        pelvis_frame=args.pelvis_frame,
        depth_topic=args.depth,
        info_topic=args.info,
        head_source=args.head.name,
    )
    session = Session(args.full_trace, meta, args.trace_seconds)
    os.environ[ENV] = str(session.root)
    return session
