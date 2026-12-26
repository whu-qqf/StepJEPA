"""Compare the full BEV student with the four completed reference runs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[3]
BASE = DATA.parent / 'final_equivariant_3000_3000/evaluation'
REF = DATA.parent / 'equivariant_substep_delay_3000_3000/evaluation'
MODELS = ['D', 'F3', '926dc68', 'E', 'bev_full']
STAGES = ['926dc68_S1', 'E_S1', 'bev_full_S1']


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def courses(path, reference, occlusion):
    doc = json.loads(path.read_text())
    for field in ('start_goal_x_m', 'difficulty_rows', 'terrain_section_m', 'route_command',
                  'goal_radius_m', 'sample_footprint', 'episode_length_s', 'early_fall_exclusion_s'):
        assert doc[field] == reference[field], field
    assert doc['seed'] == 611 and doc['occlusion_percent'] == occlusion
    stats = doc['statistics']
    assert len(stats) == 14 and stats.keys() == reference['statistics'].keys()
    counts = ('success', 'fall', 'stalled')
    assert all(r['total'] == sum(r[k] for k in counts) == 256 for r in stats.values())
    groups = {'All (14)': list(stats), 'Paper (13)': set(stats) - {'concentric_gaps'},
              'Sparse (3)': ['stepping_stones', 'narrow_stepping_stones', 'pallets']}
    for group, names in groups.items():
        stats[group] = {k: sum(stats[n][k] for n in names) for k in (*counts, 'total')}
    for row in stats.values():
        row['success_pct'] = 100 * row['success'] / row['total']
    return stats


def flat(folder, sim):
    results = {}
    n = 32 if sim == 'isaac' else 1
    for kind in ('flat', 'multi'):
        source = folder / ('Final_' + kind)
        trials = read_csv(source / (sim + '_runs.csv'))
        for row in read_csv(source / (sim + '_summary.csv')):
            protocol, speed = row['protocol'], float(row['speed'])
            case = f'{protocol}_{speed:.3f}'
            batch = [r for r in trials if r['protocol'] == protocol and float(r['speed']) == speed]
            assert len(batch) == int(row['n']) == n and case not in results
            values = {k: float(v) if v else None for k, v in row.items() if k not in ('protocol', 'sim', 'speed', 'n')}
            values['fall'] = sum(r['reason'] in ('fall_guard', 'bad_orientation') for r in batch)
            if protocol in ('straight', 'restart') and values['vx'] is not None:
                values['abs_mean_tracking_error'] = abs(values['vx'] - speed)
            results[case] = values
    assert len(results) == 25
    return results


def report(folder, test=False):
    reference = read_csv(REF / 'E_vs_D_vs_F3_vs_926dc68.csv')
    runs = {sim: flat(folder, sim) for sim in ('isaac', 'mujoco')}
    terrain = {}
    for occlusion in (0, 50):
        ref = json.loads((BASE / f'stage2_course_{occlusion}.json').read_text())
        for stage in (1, 2):
            file = folder / f'stage{stage}_course_{occlusion}.json'
            terrain[occlusion, stage] = courses(file, ref, occlusion)
    rows = []
    index = {}
    for r in reference:
        suite, case, metric = r['suite'], r['condition'], r['metric']
        if suite not in ('course', 'isaac', 'mujoco'):
            continue
        values = {m: float(r[m]) if r[m] else None for m in MODELS[:-1] + STAGES[:-1]}
        if suite == 'course':
            oc, name = case.split('% ', 1)
            for stage, model in [(1, 'bev_full_S1'), (2, 'bev_full')]:
                results = terrain[int(oc), stage][name]
                assert results['total'] == int(r['n_each'])
                values[model] = results[metric]
        else:
            values['bev_full'] = runs[suite][case].get(metric)
        for model in MODELS[:-1]:
            if values['bev_full'] is not None and values[model] is not None:
                values['delta_vs_' + model] = values['bev_full'] - values[model]
        assert all(v is None or math.isfinite(v) for v in values.values())
        rows.append(dict(suite=suite, condition=case, metric=metric, n_each=r['n_each'], **values))
        index[suite, case, metric] = values
    lines = ['# 全图 BEV 与局部落脚点策略对照', '',
             '直接对照为 926dc68。全图学生以 2×21×23 高程和支撑概率替代落脚点局部观测。D、F3、E 为历史参照。', '',
             '固定路线种子为 611，每类 256 次。成功率单位为 %。未标注阶段的策略使用 Stage 2。', '']

    def table(head, body):
        lines.extend(['|' + '|'.join(head) + '|', '|' + '---|' * len(head)])
        for row in body:
            cells = ['—' if x is None else f'{x:.3f}' if isinstance(x, float) else str(x) for x in row]
            lines.append('|' + '|'.join(cells) + '|')
        lines.append('')

    for oc in (0, 50):
        lines.extend([f'## 固定路线遮挡 {oc}%', ''])
        data = []
        for name in terrain[oc, 2]:
            values = index['course', f'{oc}% {name}', 'success_pct']
            data.append([name, *[values[m] for m in MODELS + STAGES], values['delta_vs_926dc68']])
        table(['地形', *MODELS, *STAGES, 'S2 差值（百分点）'], data)
    lines.extend(['平地采用 Q0、深度延迟 1 帧。每档 Isaac 32 次、MuJoCo 1 次。目标角超限率按限幅前任一关节越过硬限位的帧计算。各档等权。', ''])
    for sim, cases in runs.items():
        lines.extend([f'## {sim} 平地', ''])
        summary = []
        for model in MODELS:
            def avg(prefix, key, scale=1):
                seq = [index[sim, c, key][model] for c in cases if c.startswith(prefix)]
                valid = [v for v in seq if v is not None]
                return mean(valid) * scale if valid else None
            summary.append([model, avg('straight', 'start_success_rate', 100), avg('straight', 'moving_mae'),
                            avg('straight', 'abs_yaw_deg'), avg('straight', 'abs_lateral_m'),
                            avg('straight', 'any_joint_limit_fraction', 100), avg('restart', 'stop_speed_2s'),
                            avg('goal', 'reached', 100), avg('multispeed', 'moving_mae')])
        table(['策略', '起步%', '直行MAE m/s', '绝对偏航°', '绝对横移m', '超限%', '停后2s残速 m/s', '到达%', '变速MAE m/s'], summary)
        detail = []
        for case in sorted(cases):
            for m in MODELS:
                detail.append([case, m, *[index.get((sim, case, k), {}).get(m) for k in
                              ('vx', 'yaw_deg', 'lateral_m', 'moving_mae', 'any_joint_limit_fraction', 'fall', 'early_termination')]])
        table(['场景', '模型', '实速m/s', '偏航°', '横移m', 'MAE m/s', '超限比例', '跌倒数', '提前结束数'], detail)
    if test:
        assert all(r['bev_full'] == r['E'] for r in rows if r['E'] is not None)
        print('Historical replay passed', len(rows))
        return
    fields = ['suite', 'condition', 'metric', 'n_each', *MODELS, *STAGES] + ['delta_vs_' + m for m in MODELS[:-1]]
    with (folder / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    report(DATA / 'evaluation')
