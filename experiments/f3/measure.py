from pathlib import Path
import json
import hashlib
import torch
from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.student_symmetry import symmetric_flat_probe

def measure(path):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    assert saved["mode"]=="elev_support" and saved["actor_encoding"]=="wys_rel_v1" and saved["stage"]==2
    policy=GuideWalkActorCritic("elev_support",299,894,29,equivariant_actor=saved.get("equivariant_actor",False))
    policy.load_state_dict(saved["model"],strict=True)
    policy.eval()
    return symmetric_flat_probe(lambda x:policy.mean({"student": x}),"cpu")

if __name__=="__main__":
    import sys
    for p in sys.argv[1:]:
        print(p,hashlib.sha256(Path(p).read_bytes()).hexdigest(),json.dumps(measure(p)))
