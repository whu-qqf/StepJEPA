import csv

def report(data,folder,partial):
    rows=['# F3 探针验收','', '平地为 Q0、30 秒、零侧向和零偏航指令，未使用航向反馈。MuJoCo 每档 1 次，Isaac Lab 每档 32 次。']
    checks=[]
    def check(label, v, ok):
        checks.append(ok)
        rows.append(f"- {'通过' if ok else '未通过'}　{label}，实测 {v:.6g}")
    def get(sim,case,metric,model='F3'):
        if metric == 'stop_speed_2s' and case.startswith('straight_'):
            return None
        return data.get((sim,case,metric),{}).get(model)
    speeds=[.16,.18,.185,.19,.20,.22,.25,.30]
    def straight(sim,key,low=0):
        return [get(sim,f'straight_{v:.3f}',key) for v in speeds if v>=low]
    def peak(sim,key,low=0):
        return max(map(abs,straight(sim,key,low)))
    rows+=['','四组 MuJoCo 均以 25 m 射线搜索范围重跑，网络深度上限保持 2.5 m。Isaac Lab 复用 D、F、F2 同协议原始结果。',
           '偏航沿用 F2 的 8° 和 12° 判据。地形目标按 99.5%、94%、45% 作为对照线。','', '## 逐项判定','']
    v=get('symmetry','fixed','sym_probe_mse')
    check('对称输入 MSE < 1e-12',v,v<1e-12)
    for k in ('sym_probe_max_diff','sym_probe_ankle_diff','sym_probe_waist_yaw','sym_probe_hip_yaw_sum'):
        v=abs(get('symmetry','fixed',k))
        check(f'对称输入 {k} 绝对值 < 1e-6',v,v<1e-6)
    v=sum(straight('mujoco','start_successes'))
    check('MuJoCo 固定直行 8 档全部起步',v,v==8)
    v=peak('isaac','abs_mean_tracking_error',.18)
    check('Isaac 0.18 至 0.30 各档平均绝对速度偏差均 < 0.02 m/s',v,v<.02)
    for sim in ('isaac','mujoco'):
        v=get(sim,'multispeed','early_termination')
        check(f'{sim} 变速无跌倒或其他提前终止',v,v==0)
        v=get(sim,'multispeed','decel_stop')
        if v is None:
            checks.append(False)
            rows.append(f'- 未完成　{sim} 缺少完整减速段')
        else:
            check(f'{sim} 减速停步比例为零',v,v==0)
        v=sum(straight(sim,'early_termination'))
        check(f'{sim} 固定直行全部跑满 30 秒',v,v==0)
    v=peak('isaac','yaw_deg')
    check('Isaac 各档有符号平均偏航的最大绝对值 < 8°',v,v<8)
    completed=[f'straight_{v:.3f}' for v in speeds if v>=.2 and get('mujoco',f'straight_{v:.3f}','seconds')==30]
    v=max((abs(get('mujoco',c,'yaw_deg')) for c in completed), default=float('nan'))
    check(f'MuJoCo 0.20 至 0.30 直行需全部完成且最大绝对偏航 < 12°（完成 {len(completed)}/4 档）',v,v<12 and len(completed)==4)
    for sim in ('isaac','mujoco'):
        v=sum(get(sim,f'restart_{s:.3f}','early_termination') for s in speeds)
        check(f'{sim} 启停全部跑满 30 秒',v,v==0)
    with (folder/'F3_flat/mujoco_runs.csv').open() as fp:
        for r in csv.DictReader(fp):
            if r['reason']!='duration' and r['protocol'] in ('straight','restart'):
                rows.append(f"- MuJoCo {r['protocol']} {r['speed']} m/s 在 {r['seconds']} 秒因 {r['reason']} 结束，骨盆高度 {float(r['end_z_m']):.3f} m，倾角 {float(r['end_tilt_deg']):.2f}°。")
    if not partial:
        for case,bound in [('0% Paper (13)',99.5),('50% Paper (13)',94.),('0% concentric_gaps',45.)]:
            v=get('course',case,'success_pct')
            check(f'{case} 成功率 ≥ {bound}%',v,v>=bound)
    rows+=['','数值门槛均通过，左右踝对称性另列供核对。' if all(checks) else '未达到全部数值门槛。','',
           '踝越界差未指定判定阈值。表中分别列出每侧原始目标超硬限位的帧占比。速度偏差按各回合平均速度与指令之差的绝对值取均值，逐帧 MAE 另列。']
    rows+=['','## 固定直行四组对照','','每格为有符号均值 / 绝对值均值，单位为度。未跑满的回合计入实际时长，见 CSV。','','|仿真|速度|D|F|F2|F3|','|---|---|---|---|---|---|']
    for sim in ('mujoco','isaac'):
        for v in speeds:
            case=f'straight_{v:.3f}'
            pair=[f"{get(sim,case,'yaw_deg',m):+.2f} / {get(sim,case,'abs_yaw_deg',m):.2f}" for m in ('D','F','F2','F3')]
            rows.append(f'|{sim}|{v}|'+'|'.join(pair)+'|')
    for sim in ('mujoco','isaac'):
        for mode in ('straight','restart'):
            rows+=['',f'## F3 {sim} {mode}','','|指令|起步率|实速|速度偏差|逐帧 MAE|有符号偏航 °|绝对偏航 °|横移 m|停车 2 s 残速|左踝 %|右踝 %|','|'+ '---|'*11]
            for v in speeds:
                vals=[get(sim,f'{mode}_{v:.3f}',m) for m in ('start_success_rate','vx','abs_mean_tracking_error','moving_mae','yaw_deg','abs_yaw_deg','lateral_m','stop_speed_2s','left_ankle_limit_fraction','right_ankle_limit_fraction')]
                line=[v]+vals[:-2]+[100*x for x in vals[-2:]]
                rows.append('|'+'|'.join('—' if x is None else f'{x:.4f}' for x in line)+'|')
        rows+=['',f'## {sim} 连续变速','','|指标|D|F|F2|F3|','|---|---|---|---|---|']
        for k in ['moving_mae','mae_0_2','mae_5_8','mae_11_14','mae_17_20','mae_21_24','mae_27_30','fall','decel_stop','multispeed_stop_speed_2s','yaw_deg','lateral_m']:
            vals=[get(sim,'multispeed',k,m) for m in ('D','F','F2','F3')]
            rows.append('|'+k+'|'+'|'.join('—' if v is None else f'{v:.5f}' for v in vals)+'|')
    if not partial:
        rows+=['','## 固定路线成功率（%）','','每类 256 次，seed 611。平台路线使用目标位置与航向反馈，前速上限 0.6 m/s，转速上限 1 rad/s，到达半径 0.4 m，最长 120 秒。Paper 13 排除同心沟。','',
               '|遮挡及地形|D|F|F2|F3|','|---|---|---|---|---|']
        for (suite,c,k),row in data.items():
            if suite=='course' and k=='success_pct':
                rows.append('|'+c+'|'+'|'.join(f'{row[m]:.2f}' for m in ('D','F','F2','F3'))+'|')
    (folder/('flat.md' if partial else 'report.md')).write_text('\n'.join(rows)+'\n')
    print('\n'.join(rows[:22]))
