import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import mujoco as mj
from deploy import g1
from deploy.g1 import DT, Inference, State, WYS_FROM_SDK, SDK_NAMES, rotation
from deploy.sim2sim import Camera, scene, DEFAULT_DIR
from deploy.sim_drive import SimDrive
from deploy.control import SimControl, ControlFault
from flat_metrics import OUT, CASES, FIELDS, PROFILE, metrics, summarize
import os
from ray_check import FlatCamera

# SDK order, from G1_CFG velocity_limit_sim. Diagnostic only.
LIMITS=np.array([32,20,32,20,37,37]*2+[32,37,37]+[37,37,37,37,37,22,22]*2)


def run(mode, speed, camera_type=FlatCamera):
    m,d,_,_=scene(DEFAULT_DIR/'g1.xml', 0, .10, .38)
    ids=np.array([m.joint(name).id for name in SDK_NAMES])
    motors=np.array([m.actuator(name).id for name in SDK_NAMES])
    ankles=[SDK_NAMES.index(s+'_ankle_pitch_joint') for s in ('left','right')]
    q=m.jnt_qposadr[ids]
    dq=m.jnt_dofadr[ids]
    drive=SimDrive(m,ids,motors,'limited')
    control=SimControl(Inference('cpu',1,fast=False),m.jnt_range[ids],limited=True)
    camera=camera_type(m)
    poses=[]
    control.align(d.qpos[q],20)

    def advance(raw):
        drive.prepare(raw)
        peak=np.zeros(29)
        for _ in range(round(DT/m.opt.timestep)):
            tick=drive.step(d,control.read(d.time))
            peak=np.maximum(peak,abs(tick['drive_dq_sdk']))
        return peak

    frames=[]
    reason='duration'
    try:
        for _ in range(20):
            control.align_tick(d.time)
            advance(control.read(d.time))
        control.start(d.qpos[q])
        for i in range(1500):
            mj.mj_forward(m,d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.time+1e-6<(i+20)*DT:
                control.fault('simulation_diverged')
            base=rotation(d.qpos[3:7])
            mat=base.as_matrix()
            poses.append([*d.qpos[:3],np.degrees(np.arccos(np.clip(mat[2,2],-1,1)))])
            if mat[2,2]<.5 or d.qpos[2]<.42:
                control.fault('fall_guard')
            state=State(base,d.qvel[3:6],base.inv().apply(d.qvel[:3]),
                        d.qpos[q][WYS_FROM_SDK],d.qvel[dq][WYS_FROM_SDK])
            x,y=d.qpos[:2]
            yaw=np.arctan2(mat[1,0],mat[0,0])
            vx,w=speed,0.
            if mode=='multispeed':
                vx=PROFILE[i]
            if mode=='restart' and (i<100 or 600<=i<850):
                vx=0.
            if mode=='goal':
                dx,dy=4-x,-y
                if np.hypot(dx,dy)<=.4:
                    reason='reached'
                    break
                e=np.arctan2(dy,dx)-yaw
                w=np.clip(2*np.arctan2(np.sin(e),np.cos(e)),-1.,1.)
                vx=np.clip(2*(dx*np.cos(yaw)+dy*np.sin(yaw)),0.,speed)
            command=np.array([vx,0.,w],dtype=np.float32)
            out=control.step(d.time,camera.capture(m,d),state,command,
                             state_t=d.time,depth_t=d.time,command_t=d.time)
            peak=advance(out['target_raw_sdk'])
            frames.append([x,y,yaw,*state.linear[:2],*command,*out['outside_sdk'][ankles],
                           peak.max(),(peak/LIMITS).max()])
        control.close()
    except ControlFault as exc:
        reason=str(exc)
    a=np.asarray(frames)
    np.savez_compressed(OUT/f'mj_{mode}_{speed:.3f}.npz',frames=a,fields=FIELDS,reason=reason,xyz_tilt_deg=poses)
    if not frames:
        raise RuntimeError(reason)
    return dict(metrics(a,'mujoco',mode,speed,0,reason),end_z_m=poses[-1][2],end_tilt_deg=poses[-1][3])


if __name__=='__main__':
    torch.set_num_threads(1)
    g1.BUNDLE=Path(os.environ.get('SIM_BUNDLE',str(Path(__file__).resolve().parent/'sim_bundle')))
    if os.environ.get("MULTISPEED") != "1":
        CASES[:] = [(m,v) for m,v in CASES if m != "goal"]
    rows=[]
    for mode,speed in CASES:
        rows.append(run(mode,speed))
        print(rows[-1],flush=True)
    summarize(rows,'mujoco')
