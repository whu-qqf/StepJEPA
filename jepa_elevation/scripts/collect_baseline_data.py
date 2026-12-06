"""Collect separate scene seeds sequentially; no parallel simulation processes."""
import json
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WYS = Path('/workspace/watch_your_step')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device', default='cuda:0')
args = parser.parse_args()
plan = {"train": [101, 102], "val": [201], "test": [301]}
output = ROOT / 'artifacts' / 'baseline_v1'
output.mkdir(parents=True, exist_ok=True)
split_file = output / 'splits.json'
if split_file.exists():
    existing = json.loads(split_file.read_text())
    if existing['status'] == 'complete':
        raise SystemExit('Collection already complete')
splits = {key: [f'{terrain}_s{seed}' for seed in seeds for terrain in ['slope', 'stairs']]
          for key, seeds in plan.items()}
expected = {"version": 1, "runs": splits,
    "protocol": "whole simulation run; disjoint environment AND terrain generator seeds; shared terrain families",
    "status": "collecting"}
if split_file.exists() and json.loads(split_file.read_text())['runs'] != splits:
    raise SystemExit('Existing split plan differs')
split_file.write_text(json.dumps(expected, indent=2))
env = dict(os.environ, OMNI_KIT_ACCEPT_EULA='YES', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
           PYTHONPATH=f'{WYS}/vendor/rsl_rl_3_3_0:{WYS}')
for split, seeds in plan.items():
    for seed in seeds:
        for terrain in ['slope', 'stairs']:
            name = f'{terrain}_s{seed}'
            print(f'Collect {split}/{name}', flush=True)
            manifest_path = output / name / 'manifest.json'
            if manifest_path.exists() and json.loads(manifest_path.read_text())['status'] == 'complete':
                subprocess.run([str(WYS / '.venv/bin/python'), 'scripts/audit_depth_dataset.py', str(output / name)],
                               cwd=WYS, env=env, check=True, stdout=subprocess.DEVNULL)
                print(f'Already complete: {name}', flush=True)
                continue
            if (output / name).exists():
                raise RuntimeError(f'Partial output requires inspection: {output/name}')
            command = [str(WYS / '.venv/bin/python'), 'scripts/collect_depth.py', '--headless',
                '--device', args.device, '--terrain', terrain, '--motion', 'policy', '--seed', str(seed),
                '--checkpoint', 'logs/rsl_rl/g1_fpm/2026-10-30_20-48-01_official_full_resume_8192/model_30000.pt',
                '--steps', '500', '--num_envs', '4', '--shard_steps', '100', '--output', str(output / name)]
            with (output / f'{name}.log').open('w') as log:
                subprocess.run(command, cwd=WYS, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([str(WYS / '.venv/bin/python'), 'scripts/audit_depth_dataset.py', str(output / name)],
                           cwd=WYS, env=env, check=True, stdout=subprocess.DEVNULL)
            print(f'Passed {name}', flush=True)
data = json.loads(split_file.read_text())
data['status'] = 'complete'
split_file.write_text(json.dumps(data, indent=2))
print('Collection and audits complete', flush=True)
