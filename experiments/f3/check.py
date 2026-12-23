import json
from pathlib import Path
import flat_mj as sim
import torch
import numpy as np
from ray_check import FlatCamera, Camera

torch.set_num_threads(1)
src=Path('/workspace/jepa_supplement/bev_sru_closed_loop/f2_sym_straight_probe_800/evaluation')
sim.g1.BUNDLE=src/'sim_bundle'
out=Path(__file__).resolve().parents[3]/'diagnostics'
results=[]
class Compare(FlatCamera):
    def capture(self,m,d):
        old=Camera.capture(self,m,d)
        new=super().capture(m,d)
        if not (old[18:,16:48]>0).any():
            crop=new[18:,16:48]
            ids=self.ids.reshape(36,64)[18:,16:48]
            sample.update(crop_5m=0,crop_25m=int((crop>0).sum()),depth_min=float(crop.min()),
                          depth_max=float(crop.max()),geoms=[int(i) for i in np.unique(ids)],
                          plane_ids=np.flatnonzero(m.geom_type==0).tolist())
            return old
        return old

for mode,v in [('straight',.25),('straight',.30),('restart',.30)]:
    sample=dict(protocol=mode,speed=v)
    name=f'mj_{mode}_{v:.3f}.npz'
    ref=np.load(src/'F2_flat'/name)['frames']
    for label,cam in [('original',Compare),('extended',FlatCamera)]:
        sim.OUT=out/label
        sim.OUT.mkdir(exist_ok=True)
        result=sim.run(mode,v,cam)
        data=np.load(sim.OUT/name)
        a=data['frames']
        sample[label]=dict(reason=result['reason'],seconds=result['seconds'],xyz_tilt_last5=data['xyz_tilt_deg'][-5:].tolist(),
                           prefix_identical=np.array_equal(ref,a[:len(ref)]),yaw_deg=result['yaw_deg'])
        print(label,sample,flush=True)
    results.append(sample)
    (out/'depth_replay.json').write_text(json.dumps(results,indent=2)+'\n')
