from pathlib import Path
import os,json,sys,torch,re,math
d=Path(os.environ['D'])
base=d.parent/'equivariant_substep_delay_3000_3000/elev_support'
kind=sys.argv[1]
n=5 if kind=='smoke' else 300
if kind=='first': n=1
for g,w in [('E0',-.03),('EV2',-.09)]:
    p=(d/'smoke' if kind=='smoke' else d)/g
    log=(d/'logs'/f'{"smoke" if kind=="smoke" else "train"}_{g}.log').read_text()
    if kind=='smoke':assert log.count('[PHYSX SUBSTEP TARGET]')==4 and '[WYS] clean 99D parity passed' in log
    assert '[FPM PARITY] passed' in log and '[ONLINE ALIGNMENT CHECK]' in log and 'Traceback' not in log
    assert float(re.search(r'joint_speed_limit_penalty\s*\|\s*([-0-9.]+)',log)[1])==w
    cfg=json.loads((base/'config.json').read_text())
    cfg.update(stage1_iterations=0,stage2_iterations=5 if kind=='smoke' else 300,stage2_restart_after=2 if kind=='smoke' else 0,warm_start_stage2=str(base/'stage2_final.pt'),joint_speed_penalty_weight=w)
    cfg['joint_speed_penalty']['weight']=w
    knee,mode,acc=(9.,'mean',0.) if g=='E0' else (8.5,'mean_max',-.12)
    cfg['joint_speed_penalty']['aggregation']=mode
    cfg['joint_speed_penalty']['soft_limits_rad_s']['knee']=knee
    cfg.update(save_interval=1 if kind=='smoke' else 50,action_acc_l2_weight=acc,
               teacher=str(d/'source/stepjepa/weights/wys_teacher/model_30000.pt'),
               reconstructor=str(d/'source/deploy/stepjepa/weights/bev_sru_checkpoint.pt'))
    got=json.loads((p/'config.json').read_text())
    assert got==cfg,[(k,v,got.get(k)) for k,v in cfg.items() if got.get(k)!=v]
    assert json.loads((p/'layout_warm_start.json').read_text())['environment_counts']['flat']==93
    def read(name):
        rows=[json.loads(x) for x in (p/(name+'.jsonl')).read_text().splitlines()]
        json.dumps(rows,allow_nan=False)
        return rows
    t=read('training')
    assert [r['iteration'] for r in t[:n+1]]==list(range(n+1))
    assert all(r['stage']==2 and r.get('sym_loss',0)==r.get('sym_probe_mse',0)==0 for r in t)
    assert t[0]['sym_probe_mse']==0
    assert all(r['reset_queue_errors']==0 for r in read('delay_diagnostics'))
    speeds=[r for r in read('joint_speed_diagnostics') if r['stage']==2]
    assert speeds and speeds[0]['iteration']==1
    for r in speeds:
        assert r['soft_limits']==[knee,knee]+[8.5]*4 and r['mode']==mode
        assert r['reward_weights'].get('action_acc_l2',0)==acc
        assert r['reward_weights']['joint_speed_limit_penalty']==w
        assert r['reward_weights']['action_rate_l2']==-.01
        delay=next(a for a in read('delay_diagnostics') if a['iteration']==r['iteration'])
        assert math.isclose(r['reward_means'].get('action_acc_l2',0),acc*delay['action_second_difference_mse'],rel_tol=1e-4)
        val=r['reward_means']['joint_speed_limit_penalty']
        coef=val/r['penalty_unweighted']
        assert math.isclose(coef,w,rel_tol=1e-4),(coef,w)
        if r['iteration'] in [1,n]:print(g,r['iteration'],val,coef,r['penalty_abs_reward_fraction'])
    if kind!='first':
        assert speeds[-1]['iteration']==n and t[-1]['sym_probe_mse']==0
        for i in range(cfg['save_interval'],n+1,cfg['save_interval']):
            ck=torch.load(p/f'stage2_{i}.pt',map_location='cpu',weights_only=True)
            assert ck['iteration']==i and ck['action_acc_l2_weight']==acc
            assert ck['joint_speed_penalty_mode']==mode and ck['joint_speed_soft_limit_knee']==knee
            assert all(torch.isfinite(a).all() for a in ck['model'].values())
        c=torch.load(p/'stage2_final.pt',map_location='cpu',weights_only=True)
        assert c['iteration']==n and c['stage']==2 and c['joint_speed_penalty_weight']==w
        assert all(torch.isfinite(a).all() for a in c['model'].values())
    print(g,t[n])
print(kind,'PASS')
