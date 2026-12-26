import ast
import json
import math
from pathlib import Path

import torch

from fpm.guidewalk_policy import GuideWalkActorCritic
from fpm.student_symmetry import symmetric_flat_probe

root = Path(__file__).resolve().parents[3]
run = root / 'smoke'
log = (root / 'logs/smoke.log').read_text()
assert log.count('[BEV FULL] 1065D student') == log.count('[WYS] clean 99D parity passed') == 3
assert 'Loaded ' + str(run / 'stage2_2.pt') in log
assert '[FPM PARITY]' not in log
for token in ('[ENV COUNTS] ', '[ONLINE ALIGNMENT CHECK] '):
    values = [ast.literal_eval(chunk.splitlines()[0]) for chunk in log.split(token)[1:]]
    assert len(values) == 3
    for item in values:
        if 'flat' in item:
            assert item['flat'] == 93 and sum(item.values()) == 1024
        else:
            assert 3 <= item['prediction_mae_cm'] <= 5
            print(item)
config = json.loads((run / 'config.json').read_text())
base = json.loads((root.parent / 'final_equivariant_3000_3000/elev_support/config.json').read_text())
exclude = {'teacher', 'reconstructor', 'mode', 'equivariant_fpm', 'stage1_iterations', 'stage2_iterations', 'stage2_restart_after'}
diff = [key for key in (config.keys() | base.keys()) - exclude if config.get(key) != base.get(key)]
assert not diff, diff
assert config['mode'] == 'bev_full' and not config['equivariant_fpm'] and config['equivariant_actor']
assert config['seed'] == 411 and config['num_envs'] == 1024
assert json.loads((run / 'observation_shapes.json').read_text()) == dict(student_raw_dim=1065, actor_feature_dim=227, critic_dim=894, actions=29)
rows = [json.loads(line) for line in (run / 'training.jsonl').read_text().splitlines()]
assert all(math.isfinite(v) for r in rows for v in r.values())
for stage in (1, 2):
    updates = [r for r in rows if r['stage'] == stage and 'mean_reward' in r]
    assert [r['iteration'] for r in updates] == [1, 2, 3, 4, 5]
    print(updates[-1])
assert all(r['sym_loss'] == 0 for r in updates)
assert [r['sym_probe_mse'] for r in rows if 'sym_probe_mse' in r] == [0.] * 4
model = GuideWalkActorCritic('bev_full', 1065, 894, 29, equivariant_actor=True)
for name, stage, iteration in [('stage1_final', 1, 5), ('stage2_2', 2, 2), ('stage2_final', 2, 5)]:
    saved = torch.load(run / (name + '.pt'), map_location='cpu', weights_only=True)
    assert (saved['stage'], saved['iteration'], saved['mode']) == (stage, iteration, 'bev_full')
    assert saved['actor_encoding'] == 'wys_rel_v1' and saved['joint_limit_rewards']
    assert saved['equivariant_actor'] and not saved['equivariant_fpm']
    model.load_state_dict(saved['model'], strict=True)
    assert all(torch.isfinite(t).all() for t in model.parameters())
    probe = symmetric_flat_probe(lambda x: model.mean({'student': x}), 'cpu', 'bev_full')
    assert probe['sym_probe_mse'] == 0
    print(name, probe)
print('Smoke passed')
