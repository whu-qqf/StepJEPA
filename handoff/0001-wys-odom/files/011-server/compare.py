"""Offline only. Compare synchronized-by-receipt samples, without assuming a shared velocity origin."""
from pathlib import Path
import sys, importlib.util, hashlib, json
import numpy as np

root=Path.cwd().resolve()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
def check(ok, why):
    if not ok:
        raise ValueError(why)

for path,sha in [
    (root/'deploy/velocity.pt','60600fba9b0bfe4f8b8ffdf9ca9de9f2016e82c135744804b737e77031b70c92'),
    (root/'deploy/velocity.py','8ebae5b7d9351e40bb2c7758761ae040d00bdf45de290cf6929810b5a34c1c95'),
    (out/'kinematic_velocity.py','128f5754f10c15b7c8d4cbbab0beae89ae9346a957e443d883436c250588642c')]:
    check(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'Offline dependency mismatch: '+path.name)

from deploy.velocity import VelocityEstimator, features
from deploy.shared_sensors import SharedSamples, RobotSlot, ROBOT_SLOT_DTYPE
spec=importlib.util.spec_from_file_location('deploy.offline_fk',out/'kinematic_velocity.py')
fk=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=fk
spec.loader.exec_module(fk)

def norm(a):
    return np.linalg.norm(a,axis=1)

def main():
    with (out/'result.json').open() as file:
        report=json.load(file)
    check(all(report[k] for k in ['transport_equal','cadence_ok','header_order_ok']),'Capture quality')
    s=np.load(out/'samples.npy',allow_pickle=False)
    p=np.load(out/'packets.npy',allow_pickle=False)
    with np.load(out/'pairs.npz',allow_pickle=False) as z:
        idx=z['packet_index']
    t=s['t']-s['t'][0]
    v=s['linear']
    r=s['robot']
    check(len(t)==3000 and np.all(r['has_accel']) and np.array_equal(v,p['linear'][idx]),'Invalid pairing')
    bridge=SharedSamples(None,expected_machine=5)
    rows=[]
    for i,row in enumerate(r):
        slot=RobotSlot(**{k:row[k] for k in ROBOT_SLOT_DTYPE.names if k!='pad'})
        rows.append(features(bridge._state(slot,v[i]),slot.accel))
    x=np.stack(rows)
    est=VelocityEstimator(root/'deploy/velocity.pt')
    g=np.stack([est.step(row,stamp) for row,stamp in zip(x,t)])
    f=fk.replay(x,t)
    origin,com=f['fk_origin'],f['fk_com']
    check(all(np.isfinite(a).all() for a in (v,x,g,origin,com)), 'Non-finite result')
    with (out/'replay.npz').open('xb') as file:
        np.savez(file,t=t,packet_index=idx,odom=v,features=x,gru=g,**f)
    # No lag or fitted lever arm. These are differences, not errors against ground truth.
    def describe(i,j):
        section=slice(i,j)
        def p95(a):
            return float(np.percentile(a[section],95))
        def corr(a,b):
            a,b=a[section],b[section]
            return float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>.005 else None
        near=norm(v)<.01
        return dict(first_index=i,stop_index=j,frames=j-i,seconds_start=float(t[i]),
                    near_count=int(near[section].sum()),
                    near_fk_origin_gt_005_count=int((near & (norm(origin)>.05))[section].sum()),
                    corrected_count=int(f['fk_corrected'][section].sum()),
                    gyro_p95=p95(norm(r['gyro'])),joint_speed_max_axis_p95=p95(abs(r['dq']).max(axis=1)),
                    norm_p95_mps={k:p95(norm(a)) for k,a in
                                  [('odom',v),('fk_origin',origin),('fk_com',com),('gru',g)]},
                    difference_p95_mps={k:p95(norm(a-b)) for k,a,b in
                        [('odom_fk_origin',v,origin),('odom_fk_com',v,com),('odom_gru',v,g),('gru_fk_com',g,com)]},
                    forward_corr_odom_fk_origin=corr(v[:,0],origin[:,0]),
                    forward_corr_odom_gru=corr(v[:,0],g[:,0]))
    summary=dict(after_first_100=describe(100,len(t)),
                 sections=[describe(i,i+250) for i in range(0,len(t),250)])
    with (out/'comparison.json').open('x') as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print(json.dumps(summary['after_first_100'],indent=2,allow_nan=False))
    print('OFFLINE_COMPARISON_COMPLETE')

if __name__=='__main__':
    main()
