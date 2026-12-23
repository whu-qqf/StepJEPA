"""Offline summary of 016 only. No robot, policy, dynamics step or network."""
from pathlib import Path
import hashlib
import json
import runpy
import sys
import numpy as np

TRACE = 'ecfe5d777f2d62d92d2fdeef0550eae36b94b1e051a5c6472fb0ebba93c85ed5'
FK = '6a85366911fd388faa3488ca5a80ed3ea6463ed98f313f40cca347871cdac09a'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(z, kin, model):
    d, p = z['drive'], z['policy']
    names = [str(n.decode() if isinstance(n, bytes) else n) for n in z['sdk_names']]
    joints = [names.index(s+'_'+joint+'_joint') for joint in ('ankle_pitch','ankle_roll','knee')
              for s in ('left','right')]
    require(joints == [4,10,5,11,3,9], 'SDK ordering')
    require(np.all(d['phase']==3) and np.all(p['phase']==3), 'POLICY')
    require(np.all(np.diff(d['sent_ns'])>0) and np.all(np.diff(p['answer_ns'])>0), 'clock')
    require(np.all(np.diff(p['seq'].astype(np.int64))==1), 'sequence')
    require(all(np.isfinite(a[k]).all() for a in (p,d) for k in a.dtype.names), 'finite')
    i = np.searchsorted(p['seq'],d['reply_seq'])
    require(i.max()<len(p) and np.array_equal(p['seq'][i],d['reply_seq']), 'pairing')
    require((np.diff(i)>=0).all(), 'reply order')
    j = np.flatnonzero(p['command'][:,0]>0)
    t0 = p['answer_ns'][j[0]]
    td, tp = [(a-t0)/1e9 for a in (d['sent_ns'],p['answer_ns'])]
    latch = np.flatnonzero(d['zero_latched'])
    k = latch[0]
    require(latch[-1]-k+1==len(latch)==len(d)-k,'latch')
    l = td[k]
    require(np.all(p['command'][j[-1]+1:]==0),'zero response')
    t_zero = tp[j[-1]+1]
    wrong = (d['requested']!=p['clipped'][i]).any(1)
    geo = kin['geometry'](model,names,d['position'])
    dx, height = geo['center_feet_mm'],geo['height_gap_mm']
    before = (td>=-1)&(td<0)
    require(before.any(),'prestart')
    leg = np.abs(np.rad2deg(d['position'][:,:12]-np.median(d['position'][before,:12],0))).max(1)
    act = np.linalg.norm(p['action'],axis=1)
    gyro = np.linalg.norm(p['gyro'],axis=1)
    clip = p['raw']!=p['clipped']
    err = np.rad2deg(d['target']-d['position'])
    slew = np.abs(d['before_effort']-d['before_rate'])>1e-6
    effort = np.abs(d['target']-d['before_effort'])>1e-6

    def first(t, mask, n=1):
        idx = np.flatnonzero(np.convolve((mask & (t>=0)).astype(int),np.ones(n,int),'valid')==n)
        return round(float(t[idx[0]]),6) if len(idx) else None

    def vals(a):
        return np.asarray(a,float).round(6).tolist()

    def p95(a):
        return vals(np.percentile(np.abs(a),95,axis=0))

    out = dict(first_s=dict(leg_change_gt5deg_10writes=first(td,leg>5,10),
        foot_dx_change_gt20mm_10writes=first(td,abs(dx-np.median(dx[before]))>20,10),
        gyro_gt0p3_3replies=first(tp,gyro>.3,3),action_gt3=first(tp,act>3),
        ankle_clip=first(tp,clip[:,joints[:4]].any(1)),latch=vals(l),zero_answer=vals(t_zero)),
        mismatch_writes=int(wrong.sum()),slots=joints,windows=[],transition=[])
    for a,b in [(-1,0),(0,1),(1,2.5),(2.5,2.84),(2.84,3.342),(3.342,l),
                (l,l+.2),(l+.2,l+1),(l+1,td[-1]+.002)]:
        u = (td>=a)&(td<b)
        v = (tp>=a)&(tp<b)
        if not u.any() or not v.any():
            continue
        out['windows'].append(dict(s=vals([a,b]),n=[int(u.sum()),int(v.sum())],
            dx_mm=vals(np.percentile(dx[u],[5,50,95])),dz_mm=vals(np.percentile(height[u],[5,50,95])),
            max_leg_delta_deg=vals(leg[u].max()),gyro_p95=p95(gyro[v]),act_p95=p95(act[v]),
            vxyz_abs_max=vals(abs(p['linear'][v]).max(0)),clip_frames=int(clip[v].any(1).sum()),
            clip_by_slot=clip[v][:,joints].sum(0).tolist(),err_deg_p95=p95(err[u][:,joints]),
            dq_abs_max=vals(abs(d['velocity'][u][:,joints]).max(0)),
            slew_pct=vals(slew[u][:,joints].mean(0)*100),effort_count=int(effort[u].sum()),
            raw_vs_sent_deg_p95=p95(np.rad2deg(p['raw'][i[u]][:,joints]-d['target'][u][:,joints])),
            max_write_gap_ms=vals(np.diff(td[u]).max()*1000) if u.sum()>1 else None))
    for seq in range(int(p['seq'][j[-1]])-4,int(p['seq'][j[-1]])+6):
        for flag in (0,1):
            ix = np.flatnonzero((d['reply_seq']==seq)&(d['zero_latched']==flag))
            if not len(ix):
                continue
            h = ix[0]
            row = i[h]
            out['transition'].append(dict(seq=seq,locked=flag,writes=len(ix),
                answer_first_last_s=vals([tp[row],td[h],td[ix[-1]]]),
                cmd_vx_obs_vx=vals([p['command'][row,0],p['linear'][row,0]]),
                action_norm=vals(act[row]),mismatch=int(wrong[ix].sum()),
                max_req_minus_q_at_latch_rad=vals(abs(d['requested'][ix]-d['position'][k]).max()),
                knee_rad_raw_req_first_last_q_dq=vals([p['raw'][row,3],d['requested'][h,3],
                    d['target'][h,3],d['target'][ix[-1],3],d['position'][h,3],d['velocity'][h,3]])))
    return out


if __name__=='__main__':
    trace, fk, xml = map(Path,sys.argv[1:])
    require(digest(trace)==TRACE and digest(fk)==FK,'unexpected archive or FK helper')
    kin=runpy.run_path(str(fk))
    with np.load(trace,allow_pickle=False) as z:
        require(len(z['drive'])==15000 and len(z['policy'])==2000,'archive length')
        result=analyze(z,kin,kin['model'](xml))
    print(json.dumps(result,indent=2,allow_nan=False))
