"""Offline check for archive 013. No device access. Print only aggregate statistics."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def stats(x):
    return np.percentile(x, [50, 95]).tolist()


def cumulative(t, v):
    return np.vstack([np.zeros(3), np.cumsum(.5*(v[:-1]+v[1:])*np.diff(t)[:, None], axis=0)])


def near_event(t, x, r, linear, used, a, b):
    h = slice(a, b+1)
    dt = np.diff(t[h])
    speed = norm(linear[h])
    dp = x[b]-x[a]
    dv = cumulative(t[h], r[h].apply(linear[h]))[-1]
    # Any pointwise orthogonal choice of velocity axes has this trapezoid bound.
    bound = float(.5*(speed[:-1]+speed[1:]) @ dt)
    gap = float(max(0., norm(dp)-bound))
    theta = float((r[a].inv()*r[b]).magnitude())
    factor = 2*np.sin(theta/2)
    return dict(packets=len(speed), unselected=int((~used[h]).sum()),
                above_or_equal_001=int((speed >= .01).sum()), max_speed_mps=float(speed.max()),
                elapsed_header_s=float(dt.sum()), max_interval_s=float(dt.max()),
                pose_m=float(norm(dp)), pose_dx_start_m=float(r[a].inv().apply(dp)[0]),
                max_pose_step_m=float(norm(np.diff(x[h], axis=0)).max()),
                twist_child_dx_start_m=float(r[a].inv().apply(dv)[0]),
                twist_child_m=float(norm(dv)), path_bound_m=bound, gap_lower_m=gap,
                angle_rad=theta, gap_after_20cm_lower_m=float(max(0., gap-.2*factor)))


def paired(t, x, path):
    # Fit one horizontal scalar on the first block only. No rotation or time correction.
    def block(lo, hi):
        i = np.arange(np.searchsorted(t, lo), np.searchsorted(t, hi)-25, 25)
        j = i+25
        return (path[j]-path[i])[:, :2], (x[j]-x[i])[:, :2]
    u, v = block(10, 24)
    require((u*u).sum()>1e-8, 'no motion for scale fit')
    alpha = float((u*v).sum()/(u*u).sum())

    def score(u, v):
        moving = (norm(u)>.05) & (norm(v)>.05)
        dots = (u[moving]*v[moving]).sum(axis=1)
        c = dots/(norm(u[moving])*norm(v[moving]))
        angle = np.rad2deg(np.arccos(np.clip(c, -1, 1)))
        return dict(windows=len(u), pose_xy_m=stats(norm(v)), twist_xy_m=stats(norm(u)),
                    twist_longer=int((norm(u)>norm(v)).sum()), direction_count=int(moving.sum()),
                    abs_heading_diff_deg=stats(angle) if len(angle) else None,
                    error_xy_m=stats(norm(u-v)), scaled_error_xy_m=stats(norm(alpha*u-v)))
    return dict(scale=alpha, fit=score(u, v), held_out=score(*block(25, 40)))


def run(folder):
    p = np.load(folder/'packets.npy', allow_pickle=False)
    with np.load(folder/'pairs.npz', allow_pickle=False) as pairs:
        idx = pairs['packet_index'].astype(np.int64)
        require(len(p)==3086 and idx.shape==(3000,) and 0<=idx[0]<=idx[-1]<len(p)
                and np.all(np.diff(idx)>=0) and idx[-1]-idx[0]==3070
                and len(np.unique(idx))==2996, 'wrong archive')
        for k in ['packed99_linear', 'packed70_linear']:
            require(np.array_equal(pairs[k], p['linear'][idx].astype('f4')), 'pair mismatch')
    p_offset = idx[0]
    p = p[idx[0]:idx[-1]+1]
    idx = idx-idx[0]
    used = np.zeros(len(p), bool)
    used[idx] = True
    events = [(258,290), (2103,2165), (2303,2342), (2372,2999)]
    near = np.zeros(len(idx), bool)
    for i,j in events:
        near[i:j+1] = True
    t = (p['header_ns']-p['header_ns'][0])*1e-9
    x, q, linear = [p[k].astype(float) for k in ('xyz','xyzw','linear')]
    require(np.all(p['frame']=='odom') and np.all(p['child']=='robot_center')
            and np.isfinite(x).all() and np.isfinite(linear).all()
            and np.all(abs(norm(q)-1)<.02) and np.all((np.diff(t)>0)&(np.diff(t)<=.06))
            and np.array_equal(norm(linear[idx])<.01, near), 'unexpected input')
    with np.load(folder/'replay.npz', allow_pickle=False) as z:
        require(np.array_equal(z['packet_index'], idx+p_offset)
                and np.array_equal(z['odom'], linear[idx]), 'replay mismatch')
        fk = norm(z['fk_origin'])
        require(fk.shape==(3000,) and np.isfinite(fk).all() and int((near & (fk>.05)).sum())==102,
                'FK mismatch')
    r = Rotation.from_quat(q)
    path = cumulative(t, r.apply(linear))
    i = np.arange(0,len(t)-25,25)
    diff = stats(norm((path[i+25]-path[i])-(x[i+25]-x[i])))
    event_stats = {}
    for a,b in events:
        row = near_event(t,x,r,linear,used,idx[a],idx[b])
        speeds = fk[a:b+1]
        row['fk_origin_mps'] = stats(speeds)
        row['fk_origin_first_mps'] = float(speeds[0])
        row['fk_origin_ge_015'] = int((speeds>=.15).sum())
        event_stats[str(a)] = row
    return dict(all25_diff_m=diff, near_packets=int((norm(linear)<.01).sum()),
                near=event_stats,
                paired=paired(t,x,path))


if __name__ == '__main__':
    require(len(sys.argv)==2, 'expected archive directory')
    result = run(Path(sys.argv[1]))
    require(result['near_packets']==782 and np.allclose(result['all25_diff_m'],
            [0.11803836624460039,0.22744599343277505],rtol=0,atol=1e-6), '013 baseline mismatch')
    print(json.dumps(result, indent=2, allow_nan=False))
