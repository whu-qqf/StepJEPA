from pathlib import Path
import numpy as np
import mujoco as mj
from deploy.sim2sim import Camera
from deploy.g1 import Head


class FlatCamera(Camera):
    def __init__(self, m, cutoff=25.):
        super().__init__(m)
        self.cutoff = cutoff

    def capture(self, m, d):
        rot = d.xmat[self.torso].reshape(3, 3)
        kw = dict(m=m, d=d, pnt=d.xpos[self.torso]+rot@Head.xyz, vec=(self.rays @ rot.T).reshape(-1),
                  geomgroup=np.array([1,0,1,0,0,0], np.uint8), flg_static=True, bodyexclude=self.torso,
                  geomid=self.ids, dist=self.distance, nray=len(self.ids), cutoff=self.cutoff)
        if "normal" in mj.mj_multiRay.__doc__:
            kw["normal"] = None
        mj.mj_multiRay(**kw)
        z = self.distance / self.norms
        return np.where(z < 0.1, 0., np.minimum(z, 2.5)).reshape(36,64).astype(np.float32)
