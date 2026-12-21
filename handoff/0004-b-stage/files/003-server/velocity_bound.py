"""CPU only. Bound the direct effect of changing Actor inputs 0:3 for B."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

torch.set_num_threads(1)
data = Path(sys.argv[1]).read_bytes()
sha = hashlib.sha256(data).hexdigest()
if sha != "0257210d7579b441b9bae5188980ae8794fb332f99835cfe05276f0a6cda1600":
    raise ValueError("Expected B actor.ts")
actor = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
# This pinned graph passes 0:3 unchanged and uses three unit-alpha ELUs.
code, constants = actor.code_with_constants
if code.count("torch.elu(") != 3 or code.count("torch.linear(") != 4:
    raise ValueError("Check graph")
weights = [getattr(constants, f"c{i}").detach().double() for i in (3, 5, 7, 9)]
if [tuple(w.shape) for w in weights] != [(512,299), (256,512), (128,256), (29,128)]:
    raise ValueError("Unexpected linear layers")
matrices = [weights[0][:, :3], *weights[1:3], weights[3][13:14]]
norms = [float(torch.linalg.matrix_norm(m, ord=2)) for m in matrices]
# Independent cross-check via symmetric Gram matrices.
for m, value in zip(matrices, norms):
    gram = m.T @ m if m.size(0) > m.size(1) else m @ m.T
    if not math.isclose(value, math.sqrt(float(torch.linalg.eigvalsh(gram)[-1])), rel_tol=1e-10):
        raise ValueError("Operator norm check failed")
# Round up the largest recorded speed (1.374e-5 m/s). No feedback or perception changes.
speed = 1.375e-5
direct = math.prod(norms)
print(json.dumps(dict(actor_sha256=sha, speed_mps=speed, spectral_norms=norms,
                      max_action_change_per_mps=direct,
                      left_pitch_direct_bound_deg=math.degrees(0.25 * direct * speed)),
                 indent=2, allow_nan=False))
