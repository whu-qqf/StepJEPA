import ast
import json
import math
from pathlib import Path
import sys
import torch

root=Path(__file__).resolve().parents[3]
run=sys.argv[1]
n=5 if run=='smoke' else 800
p=root/run
log=(root/'logs'/f'{run}.log').read_text()
if n==5:
    assert '[WYS] clean 99D parity passed' in log
alignment=ast.literal_eval(log.split('[ONLINE ALIGNMENT CHECK] ')[1].splitlines()[0])
assert 3<=alignment['prediction_mae_cm']<=5
counts=ast.literal_eval(log.split('[ENV COUNTS] ')[1].splitlines()[0])
assert sum(counts.values())==1024 and counts['flat']==93
cfg=json.loads((p/'config.json').read_text())
assert cfg['equivariant_actor'] and cfg['student_symmetry_augmentation'] and cfg['straight_coverage']
assert cfg['student_domain_randomization']['wys_observation_noise']
assert cfg['student_domain_randomization']['action_delay_steps']==0
assert cfg['physical_domain_randomization']['action_rate_l2']==-.01
assert len(cfg['terrain_columns'])==22 and cfg['terrain_columns'].count('flat')==2
s=cfg['stage2']
assert (s['log_ratio_clip'],s['approx_kl_early_stop'],s['learning_rate'])==(2.,.03,5e-5)
assert (s['action_std_min'],s['action_std_max'])==(.1,.2)
assert s['flat_resampling_time_s']==[5.,10.] and s['complex_resampling_time_s']==[6.,10.]
assert s['push_cooldown_steps']==50 and s['min_reference_age']==10
assert (s['flat_bc_weight'],s['complex_bc_weight'],s['symmetry_loss_weight'],s['straight_hold_mode'])==(.5,2.,0.,'full_segment')
rows=[json.loads(line) for line in (p/'training.jsonl').read_text().splitlines()]
assert [r['iteration'] for r in rows]==list(range(n+1))
for r in rows:
    assert all(math.isfinite(v) for v in r.values())
    if r['iteration']%50==0 or r['iteration'] in (10,n):
        assert r['sym_probe_mse'] < 1e-12
    if r['iteration']:
        assert 0.1<=r['action_std']<=0.2 and max(r['sym_loss_complex'],r['sym_loss_flat'],r['sym_loss'])<1e-12
ckpt=torch.load(p/'stage2_final.pt',map_location='cpu',weights_only=True)
assert ckpt['equivariant_actor']
assert ckpt['iteration']==n and ckpt['stage']==2 and all(torch.isfinite(t).all() for t in ckpt['model'].values())
print('PASS',run,alignment,rows[-1])
