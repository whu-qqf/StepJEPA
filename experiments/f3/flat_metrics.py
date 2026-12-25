import csv
import os
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parents[3]
MODEL = os.environ.get('F_MODEL','F')
OUT = Path(os.environ.get('F_OUT',str(D/'evaluation'/(MODEL+'_flat'))))
CKPT = Path(os.environ.get('F_CKPT',str(D/'probe_800/stage2_final.pt')))
SPEEDS = (.16, .18, .185, .19, .20, .22, .25, .30)
MODES = ('straight', 'restart', 'goal')
CASES = [(mode, speed) for mode in MODES for speed in SPEEDS]
PROFILE = np.repeat([0., .18, .35, .18, 0., .25], [100,300,300,300,200,300])
if os.environ.get('MULTISPEED') == '1':
    CASES = [('multispeed', 0.)]
# x,y,yaw,vx,vy,cmd_x,cmd_y,cmd_w,left_pitch_out,right_pitch_out,peak_dq,peak_dq_fraction
FIELDS = 'x y yaw vx vy cmd_x cmd_y cmd_w left_pitch_out right_pitch_out peak_dq peak_dq_fraction any_joint_out'.split()


def save_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def metrics(frames, sim, mode, speed, trial, reason):
    n = len(frames)
    assert np.isfinite(frames).all()
    x,y,yaw,vx,vy,cx,cy,cw,left,right,dq,frac,any_out = frames.T
    if mode != 'goal':
        assert not cy.any() and not cw.any()
        expected = np.full(n, speed)
        if mode == 'multispeed':
            expected = PROFILE[:n]
        if mode == 'restart':
            expected[:100] = 0; expected[600:850] = 0
        np.testing.assert_allclose(cx, expected, atol=1e-6)
    yaw = np.unwrap(yaw)
    starts, stops, means, v1, v2 = [], [], [], [], []
    sequence = mode == 'multispeed'
    segments = {'restart': [(100,600),(850,1500)], 'multispeed': [(100,1000),(1200,1500)]}
    for a,b in segments.get(mode, [(0,1500)]):
        b = min(n,b)
        if b <= a:
            continue
        if b>a+50:
            v1.append(vx[a+50])
        if b>a+100:
            v2.append(vx[a+100])
        if b>=a+250:
            means.append(vx[a+100:a+250].mean())
        # One-second windows use displacement along the heading at window start.
        idx = np.arange(a,b-50,50)
        distances = (x[idx+50]-x[idx])*np.cos(yaw[idx]) + (y[idx+50]-y[idx])*np.sin(yaw[idx])
        walk = distances >= .05
        if walk[:5].any():
            starts.append(1)
            if len(walk)>walk.argmax()+1:
                stops.append(int((~walk[walk.argmax()+1:]).any()))
        elif len(walk)>=5 or reason!='duration':
            starts.append(0)
    def mean(values):
        return float(np.mean(values)) if len(values) else None
    def residual(k):
        return float(np.hypot(vx[k],vy[k])) if mode=='restart' and k<n else None
    mask = cx>0
    extra = {}
    if sequence:
        for a,b in [(0,100),(250,400),(550,700),(850,1000),(1050,1200),(1350,1500)]:
            key = f'{a//50}_{b//50}'
            extra['vx_'+key] = mean(vx[a:b]) if n>=b else None
            extra['mae_'+key] = mean(abs(vx[a:b]-cx[a:b])) if n>=b else None
        extra['decel_stop'] = None
        if n>1000:
            i = np.arange(700,1000,50)
            dist = (x[i+50]-x[i])*np.cos(yaw[i])+(y[i+50]-y[i])*np.sin(yaw[i])
            extra['decel_stop'] = int((dist<.05).any())
    return dict(sim=sim, protocol=mode, speed=speed, trial=trial, pose='Q0', reason=reason, seconds=n*.02,
                reached=int(reason=='reached') if mode=='goal' else None,
                vx=mean(vx[mask]), vx_1s=mean(v1),vx_2s=mean(v2),vx_2_5s=mean(means),vy=mean(vy[mask]),
                x_m=float(x[-1]-x[0]), lateral_m=float(y[-1]-y[0]), abs_lateral_m=abs(float(y[-1]-y[0])),
                yaw_deg=float(np.degrees(yaw[-1]-yaw[0])),abs_yaw_deg=abs(float(np.degrees(yaw[-1]-yaw[0]))),
                start_trials=len(starts), start_successes=sum(starts), start_success_rate=mean(starts),
                walking_trials=len(stops), self_stops=sum(stops), self_stop_rate=mean(stops),
                stop_speed_1s=residual(650), stop_speed_2s=residual(700),
                left_ankle_limit_fraction=mean(left),right_ankle_limit_fraction=mean(right),
                any_joint_limit_fraction=mean(any_out),
                peak_joint_speed=float(max(dq)),sim_speed_limit_frames=int((frac>=1.).sum()),
                hardware_speed_guard='unavailable', max_abs_command_wz=float(np.abs(cw).max()),
                moving_mae=mean(abs(vx[mask]-cx[mask])),
                multispeed_stop_speed_2s=float(np.hypot(vx[1100],vy[1100])) if sequence and n>1100 else None,
                **extra)


def summarize(rows, sim):
    save_csv(OUT/f'{sim}_runs.csv', rows)
    summary=[]
    for mode,speed in CASES:
        runs=[r for r in rows if r['protocol']==mode and r['speed']==speed]
        result=dict(sim=sim,protocol=mode,speed=speed,n=len(runs),
                    early_termination=sum(r['reason'] not in ('duration','reached') for r in runs))
        for key in list(runs[0])[6:]:
            if key=='hardware_speed_guard':
                continue
            values=[r[key] for r in runs if r[key] is not None]
            result[key]=float(np.mean(values)) if values else None
        for key, num, den in [('start_success_rate','start_successes','start_trials'),
                              ('self_stop_rate','self_stops','walking_trials')]:
            trials=sum(r[den] for r in runs)
            result[key]=sum(r[num] for r in runs)/trials if trials else None
            result[den]=trials
            result[num]=sum(r[num] for r in runs)
        summary.append(result)
    save_csv(OUT/f'{sim}_summary.csv', summary)
