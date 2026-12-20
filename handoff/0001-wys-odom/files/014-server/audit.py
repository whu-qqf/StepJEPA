"""Offline 013 only. Read NumPy files, emit aggregates to stdout. No device or network API."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def norm(x):
    return np.linalg.norm(x, axis=-1)

def quantiles(x):
    return np.percentile(x,[50,95],axis=0).tolist()

def integral(t,v):
    return np.vstack([np.zeros(3),np.cumsum((v[1:]+v[:-1])*.5*np.diff(t)[:,None],axis=0)])

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>.005 else None

def axes(rot,v):
    yaw=np.arctan2(rot.as_matrix()[:,1,0],rot.as_matrix()[:,0,0])
    return dict(child=rot.apply(v),parent=v,heading=R.from_euler('z',yaw).apply(v),
                inverse=rot.inv().apply(v))

def pose_test(raw):
    t=(raw['header_ns']-raw['header_ns'][0])*1e-9
    x=raw['xyz']
    require(np.all((np.diff(t)>0)&(np.diff(t)<=.060)) and np.all(abs(norm(raw['xyzw'])-1)<.02),'bad header or pose')
    rot=R.from_quat(raw['xyzw'])
    candidates=axes(rot,raw['linear'])
    out={}
    for size in (10,25,50):
        i=np.arange(0,len(t)-size,size)
        j=i+size
        actual=x[j]-x[i]
        table=dict(windows=len(i),duration_s=quantiles(t[j]-t[i]),pose_m=quantiles(norm(actual)))
        for key,v in candidates.items():
            pos=integral(t,v)
            d=pos[j]-pos[i]
            err=d-actual
            table[key]=dict(twist_m=quantiles(norm(d)),diff_m=quantiles(norm(err)),
                            diff_xy_m=quantiles(norm(err[:,:2])),abs_z_m=quantiles(abs(err[:,2])))
        out[str(size)]=table
    return out

def feet(q):
    # First twelve SDK angles, geometry from files/011-server/kinematic_velocity.py.
    off=np.array([[0,.064452,-.1027],[0,.052,-.030465],[.025001,0,-.12412],
                  [-.078273,.0021489,-.17734],[0,-.000094445,-.30001],[0,0,-.017558]])
    pts=np.array([[.035,0,-.035],[.12,0,-.035],[-.05,0,-.035]])
    tilt=R.from_quat([0,.0873386,0,.996179]).as_matrix()
    result=[]
    for side,sign in enumerate([1,-1]):
        rot=np.eye(3)
        pos=np.zeros(3)
        for j,axis in enumerate("yxzyyx"):
            pos+=rot@(off[j]*[1,sign,1])
            if j==1: rot=rot@tilt.T
            if j==3: rot=rot@tilt
            rot=rot@R.from_euler(axis,float(q[6*side+j])).as_matrix()
        result.append(pos+pts@rot.T)
    return np.array(result)

def run(folder):
    p=np.load(folder/'packets.npy',allow_pickle=False)
    s=np.load(folder/'samples.npy',allow_pickle=False)
    with np.load(folder/'replay.npz',allow_pickle=False) as f:
        t,idx,v,fo,fc,gru,lr,ok=[f[k] for k in ('t','packet_index','odom','fk_origin',
                      'fk_com','gru','fk_feet','fk_corrected')]
    with np.load(folder/'pairs.npz',allow_pickle=False) as pairs:
        require(np.array_equal(idx,pairs['packet_index']),'index disagreement')
        for key in ('packed99_linear','packed70_linear'):
            require(np.array_equal(pairs[key],v.astype('f4')),'packing mismatch')
    require(len(p)==3086 and len(s)==len(t)==len(idx)==3000 and idx[0]>=0 and idx[-1]<len(p)
            and idx[-1]-idx[0]==3070 and np.all(np.diff(idx)>=0) and len(np.unique(idx))==2996,'not record 013')
    require(np.array_equal(t,s['t']-s['t'][0]) and np.array_equal(s['host_mono'],p['host_mono'][idx])
            and np.array_equal(v,p['linear'][idx]) and np.array_equal(s['linear'],v),'pairing mismatch')
    raw=p[idx[0]:idx[-1]+1]
    require(np.all(raw['frame']=='odom') and np.all(raw['child']=='robot_center'),'frames changed')
    near=norm(v)<.01
    runs=[(258,290),(2103,2165),(2303,2342),(2372,2999)]
    target=np.zeros(len(v),bool)
    for i,j in runs: target[i:j+1]=True
    require(np.array_equal(near,target) and int((near&(norm(fo)>.05)).sum())==102,'unexpected near-zero intervals')
    # Independently check the archived summary against the selected frames.
    summary=json.loads((folder/'comparison.json').read_text())
    for row in [summary['after_first_100']]+summary['sections']:
        h=slice(row['first_index'],row['stop_index'])
        require(row['near_count']==int(near[h].sum()) and row['corrected_count']==int(ok[h].sum()),'summary counts')
        for k,a in [('odom',v),('fk_origin',fo),('fk_com',fc),('gru',gru)]:
            require(abs(np.percentile(norm(a[h]),95)-row['norm_p95_mps'][k])<1e-6,'summary values')
    result={'pose_vs_twist':pose_test(raw),'near':{},'sections':{},'alignment':{}}
    r=s['robot']
    require(np.all(np.abs(norm(r['quat'])-1)<.02),'invalid quaternion')
    body=R.from_quat(r['quat'][:,[1,2,3,0]])
    for i,j in runs:
        a,b=idx[i],idx[j]
        h=slice(i,j+1)
        relative=body[i].inv()*body[h]
        origin_delta=integral(t[h],relative.apply(fo[h]))[-1]
        pose_delta=R.from_quat(p['xyzw'][a]).inv().apply(p['xyz'][b]-p['xyz'][a])
        twist_delta=integral(t[h],relative.apply(v[h]))[-1]
        rel=relative[-1].as_matrix()
        foot_dx=feet(r['q'][i])-feet(r['q'][j])@rel.T
        result['near'][str(i)]=dict(last=j,seconds=float(t[j]-t[i]),corrections=int(ok[h].sum()),
            lr_diff_mps=quantiles(norm(lr[h,0]-lr[h,1])),gyro_rad_s=quantiles(norm(r['gyro'][h])),
            pose_delta_start_axes_m=pose_delta.tolist(),odom_integral_imu_axes_m=twist_delta.tolist(),
            fk_integral_imu_axes_m=origin_delta.tolist(),fixed_foot_dx_m=foot_dx[:,:,0].tolist(),
            both_foot_vx_same_sign_frames=int(((lr[h,0,0]*lr[h,1,0])>0).sum()))
    for lo,hi in [(0,250),(500,2000),(1250,1500),(2500,3000)]:
        h=slice(lo,hi)
        d={}
        for name,a in [('odom',v),('fk_origin',fo),('fk_com',fc),('gru',gru)]:
            d[name]=dict(mean_xyz=a[h].mean(axis=0).tolist(),std_xyz=a[h].std(axis=0).tolist(),
                         abs_diff_odom_xyz_p95=np.percentile(abs(a[h]-v[h]),95,axis=0).tolist(),
                         vx_corr_odom=corr(a[h,0],v[h,0]))
        result['sections'][str(lo)]=d
    # Compare odom[i] against FK[i+k] on equal-size interior sets, no wrapping.
    for name,signal in [('fk_origin',fo),('fk_com',fc)]:
        def score(ids,k):
            a,b=v[ids],signal[ids+k]
            return dict(k=k,frames=len(ids),vx_mae=float(abs(a[:,0]-b[:,0]).mean()),
                        vx_corr=corr(a[:,0],b[:,0]),diff_mps=quantiles(norm(a-b)))
        train=np.arange(510,1240)
        test=np.arange(1260,1990)
        best=min((score(train,k) for k in range(-10,11)),key=lambda z:z['vx_mae'])
        result['alignment'][name]=dict(train0=score(train,0),train_best=best,
            test0=score(test,0),test_fixed=score(test,best['k']))
    return result

if __name__=='__main__':
    require(len(sys.argv)==2,'Expected directory containing the 013 recording')
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
