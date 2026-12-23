import csv
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np

from measure import measure
HERE = Path(__file__).resolve().parents[3] / 'evaluation'
BASE = Path('/workspace/jepa_supplement/bev_sru_closed_loop/wys_full_dr_sym_straight_3000_3000')
F = Path('/workspace/jepa_supplement/bev_sru_closed_loop/f_lowspeed_straight_probe_800')
rows = []
partial = '--flat' in sys.argv
check = '--check' in sys.argv
F2 = BASE.parent/'f2_sym_straight_probe_800'
models = ['D','F','F2'] if check else ['D','F','F2','F3']
paths = [BASE/'elev_support/stage2_final.pt', F/'probe_800/stage2_final.pt', F2/'probe_800/stage2_final.pt', HERE.parent/'probe_800/stage2_final.pt']
def record(suite, case, metric, vals, n):
    row = dict(suite=suite, condition=case, metric=metric, **dict(zip(models,vals)), n_each=n)
    if not check:
        for k,name in enumerate(models[:-1]):
            row['F3_minus_'+name] = vals[-1]-vals[k] if vals[-1] is not None and vals[k] is not None else None
    rows.append(row)

probes = [measure(p) for p in paths[:len(models)]]
if not check:
    assert probes[-1]['sym_probe_mse'] < 1e-12
for k in probes[0]:
    record("symmetry","fixed",k,[p[k] for p in probes],1)

def flat(model, sim, kind):
    base = HERE if sim=='mujoco' or model=='F3' else (F2 if model=='F2' else F)/'evaluation'
    folder = base / f'{model}_{kind}'
    with (folder / f'{sim}_runs.csv').open() as fp:
        runs = list(csv.DictReader(fp))
    if sim == 'isaac':
        frames = np.load(folder / 'isaac.npz')['frames']
        assert frames.shape[1] == len(runs)
    data = {}
    for i, r in enumerate(runs):
        mode, speed = r['protocol'], float(r['speed'])
        if mode == 'goal':
            continue
        key = (mode, speed, int(r['trial']))
        assert key not in data and r['pose'] == 'Q0'
        a = (frames[:round(float(r['seconds'])*50), i] if sim=='isaac' else
             np.load(folder / f'mj_{mode}_{speed:.3f}.npz')['frames'])
        assert np.isfinite(a).all() and not a[:,6:8].any()
        cmd = np.full(1500,speed)
        if mode == 'multispeed':
            cmd = np.repeat([0., .18, .35, .18, 0., .25], [100,300,300,300,200,300])
        elif mode == 'restart':
            cmd[:100] = 0
            cmd[600:850] = 0
        np.testing.assert_allclose(a[:,5],cmd[:len(a)],atol=1e-6)
        metrics = {k:float(v) for k,v in r.items() if v and k not in
                   ('sim','protocol','speed','trial','pose','reason','hardware_speed_guard')}
        metrics['ankle_gap_pp'] = 100*abs(metrics['left_ankle_limit_fraction']-metrics['right_ankle_limit_fraction'])
        metrics['early_termination'] = int(r['reason']!='duration')
        metrics['fall'] = int(r['reason'] in ('bad_orientation','fall_guard'))
        moving = a[:,5]>0
        if moving.any():
            err = a[moving,3]-a[moving,5]
            metrics['moving_mae'] = float(abs(err).mean())
            if mode != 'multispeed':
                metrics['abs_mean_tracking_error'] = abs(metrics['vx']-speed)
        data[key] = metrics
    assert len(data) == (16 if kind=='flat' else 1)*(32 if sim=='isaac' else 1)
    return data

for sim in ('mujoco','isaac'):
    for kind in ('flat','multi'):
        pair = [flat(m,sim,kind) for m in models]
        assert all(m.keys()==pair[0].keys() for m in pair)
        for case in sorted({k[:2] for k in pair[0]}):
            subsets = [[v for k,v in model.items() if k[:2]==case] for model in pair]
            for metric in sorted(set().union(*(v.keys() for s in subsets for v in s))):
                def aggregate(s):
                    v = [r[metric] for r in s if metric in r]
                    if not v:
                        return None
                    if metric in ('fall','early_termination','start_trials','start_successes','walking_trials','self_stops'):
                        return sum(v)
                    if metric in ('start_success_rate','self_stop_rate'):
                        num,den = ('start_successes','start_trials') if metric=='start_success_rate' else ('self_stops','walking_trials')
                        return sum(r[num] for r in s)/sum(r[den] for r in s) if sum(r[den] for r in s) else None
                    return mean(v)
                label = 'multispeed' if kind=='multi' else f'{case[0]}_{case[1]:.3f}'
                record(sim,label,metric,[aggregate(s) for s in subsets],len(subsets[0]))

def terrain(doc):
    t = doc['statistics']
    assert len(t)==14 and all(v['total']==256 for v in t.values())
    result = {**t,**doc['groups']}
    for label,keys in [('Paper (13)',set(t)-{'concentric_gaps'}),
                       ('Sparse (3)',{'stepping_stones','narrow_stepping_stones','pallets'})]:
        result[label]={m:sum(t[k][m] for k in keys) for m in ('success','fall','total','stalled')}
    return result

if not partial:
    for oc,ref in [(0,'evaluation/fixed_course_0.json'),(50,'paper_table/s2_50.json')]:
        d = json.loads((BASE/ref).read_text())
        docs=[d,json.loads((F/'evaluation'/f'F_course_{oc}.json').read_text())]
        docs.append(json.loads((F2/'evaluation'/f'F2_course_{oc}.json').read_text()))
        if not check:
            docs.append(json.loads((HERE/f'F3_course_{oc}.json').read_text()))
        for key in ('seed','episodes_per_terrain','occlusion_percent','difficulty_rows','start_goal_x_m',
                    'terrain_section_m','goal_radius_m','sample_footprint','route_command','episode_length_s','early_fall_exclusion_s'):
            assert all(d[key]==doc[key] for doc in docs),key
        stats=[terrain(doc) for doc in docs]
        for k,r in stats[0].items():
            assert all(r['total']==t[k]['total'] for t in stats)
            for metric in ('success','fall','stalled'):
                record('course',f'{oc}% {k}',metric,[t[k][metric] for t in stats],r['total'])
            record('course',f'{oc}% {k}','success_pct',[100*t[k]['success']/r['total'] for t in stats],r['total'])

def key(r):
    return r['suite'],r['condition'],r['metric']
data={key(r):r for r in rows}
with (F/'evaluation/D_vs_F_probe.csv').open() as fp:
    verified=0
    for r in csv.DictReader(fp):
        if r['suite']=='mujoco' or (partial and r['suite']=='course'):
            continue
        for m in ('D','F'):
            v=data[key(r)][m]
            assert (v is None and r[m]=='') or np.isclose(float(r[m]),v,atol=1e-7,rtol=1e-6), (key(r),v,r[m])
        verified+=1
print('D/F matching baseline metrics', verified)
if check:
    sys.exit(0)
name='D_vs_F_vs_F2_vs_F3_flat' if partial else 'D_vs_F_vs_F2_vs_F3_probe'
with (HERE/f'{name}.csv').open('x',newline='') as fp:
    writer=csv.DictWriter(fp,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
from decision import report
report(data,HERE,partial)
