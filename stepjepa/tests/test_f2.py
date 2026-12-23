import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess
import torch
from fpm.straight import CoverageSampler
from fpm.student_symmetry import mirror_actions, symmetric_flat_probe

root=Path(__file__).resolve().parents[1]
trainer=root/'scripts/train_bev_sru_guidewalk.py'
lab=Path('/workspace/superlocomotion/external/IsaacLab/source/isaaclab/isaaclab')

def extract(path, names, **scope):
    tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if getattr(n,'name',None) in names]
    scope.update(torch=torch)
    exec(compile(tree,str(path),'exec',flags=__import__('__future__').annotations.compiler_flag),scope)
    return NS(**scope)

class Parent:
    def reset(self,ids):
        self._resample_command(ids)

def setup(n=4,full=True):
    cls=extract(root/'fpm/mdp/commands.py',['StraightCoverageCommand'],TurnInPlaceVelocityCommand=Parent).StraightCoverageCommand
    t=object.__new__(cls)
    data=NS(root_pos_w=torch.zeros(n,3),heading_w=torch.zeros(n),root_vel_w=torch.zeros(n,6))
    def write(v,env_ids):
        data.root_vel_w[env_ids]=v
    t._env=NS(common_step_counter=0,scene={'robot':NS(data=data,device='cpu',write_root_velocity_to_sim=write)},
              command_manager=NS(get_term=lambda key:t))
    t.ids=torch.arange(n)
    t.vel_command_b=torch.zeros(n,3)
    t.vel_command_b[:,0]=.3
    t.history_step=-1
    t.full_segment=full
    t.low_speed_rewards=True
    t.seg_ref_age=torch.zeros(n,dtype=torch.long)
    t.seg_age=t.seg_ref_age.clone()
    t.push_cooldown=t.seg_age.clone()
    t.seg_ref_heading=data.heading_w.clone()
    t.seg_ref_pos=torch.zeros(n,2)
    t.sampler=CoverageSampler(t.ids%2==0)
    t.time_left=torch.full((n,),8.)
    t.is_heading_env,t.is_standing_env,t.is_turning_env=torch.ones(3,n,dtype=torch.bool)
    return t,data

def test_push():
    t,r=setup()
    ids=torch.tensor([0,2])
    cfg=NS(name="robot")
    push=extract(lab/'envs/mdp/events.py',['push_by_setting_velocity'],SceneEntityCfg=lambda _:cfg,
                 math_utils=extract(lab/'utils/math.py',['sample_uniform'])).push_by_setting_velocity
    wrapped=extract(root/'fpm/mdp/events.py',['push_by_setting_velocity_and_refresh_straight_ref'],
                    SceneEntityCfg=lambda _:cfg,push_by_setting_velocity=push).push_by_setting_velocity_and_refresh_straight_ref
    vr=dict(yaw=(-.78,.78),x=(-.5,.5))
    torch.manual_seed(11)
    push(t._env,ids,vr)
    expected=r.root_vel_w.clone()
    r.root_vel_w.zero_()
    torch.manual_seed(11)
    wrapped(t._env,ids,vr)
    assert torch.equal(r.root_vel_w,expected) and t.push_cooldown.tolist()==[50,0,50,0]
    for k in range(1,61):
        t._env.common_step_counter=k
        r.heading_w.fill_(k*.01)
        r.root_pos_w[:,0]=k
        drift=t.straight_drift_terms(t._env)
        assert t.straight_drift_terms(t._env) is drift
        assert drift[2].tolist()==[k>=60,k>=10]*2
        if k==50:
            assert t.seg_ref_pos[:,0].tolist()==[50,0,50,0]
            assert t.seg_ref_heading.tolist()==[.5,0,.5,0]
    t.reset(ids)
    assert t.seg_ref_age.tolist()==[0,60,0,60] and t.seg_ref_pos[:,0].tolist()==[60,0,60,0]

def test_geometry():
    t,r=setup()
    t.seg_ref_heading[:]=torch.tensor([0,math.pi/2,math.pi,-math.pi/2])
    r.root_pos_w[:,:2]=torch.tensor([2.,3.])
    torch.testing.assert_close(t._segment_drift(r)[1],torch.tensor([3.,-2.,-3.,2.]))
    t.seg_ref_heading.fill_(3.10)
    r.heading_w.fill_(-3.10)
    torch.testing.assert_close(t._segment_drift(r)[0],torch.full((4,),2*math.pi-6.2))

def test_defaults():
    cli={n.args[0].value:ast.literal_eval(k.value) for n in ast.walk(ast.parse(trainer.read_text()))
         if isinstance(n,ast.Call) and getattr(n.func,'attr','')=='add_argument' for k in n.keywords
         if k.arg=='default' and n.args[0].value in ['--stage2-flat-bc-weight','--stage2-sym-loss-weight','--straight-hold-mode']}
    assert list(cli.values())==[.5,1.,'window_2s']
    old={}
    exec(subprocess.check_output(['git','show','6351c86:stepjepa/fpm/straight.py'],cwd=root),old)
    for transition in (False,True):
        a,_=setup(1024,False)
        b,_=setup(1024,False)
        b.sampler=old['CoverageSampler'](b.sampler.flat)
        for t in (a,b):
            torch.manual_seed(42)
            for _ in range(4):
                t.sampler.resample(t,t.ids,transition=transition)
        for field in ('vel_command_b','is_turning_env','is_standing_env','is_heading_env','time_left'):
            assert torch.equal(getattr(a,field),getattr(b,field))

def test_sampler():
    t,_=setup(2048)
    for _ in range(5):
        t._resample_command(t.ids)
        c=t.sampler.category
        straight=((c>=1)&(c<=5))|(c==9)
        assert not t.vel_command_b[straight,1:].any()
        assert not (t.is_standing_env|t.is_heading_env|t.is_turning_env)[straight].any()
        assert ((t.time_left>=5)&(t.time_left<=10)).all()
        assert (t.time_left[1::2]==8).all()

def test_gradient():
    tr=extract(trainer,['weighted_bc'])
    x,y=[torch.randn(2,29,dtype=torch.double,requires_grad=True) for _ in range(2)]
    w=torch.tensor([.75,2.],dtype=torch.double)
    sym_loss=(y-mirror_actions(x)).square().mean()
    bc_term=tr.weighted_bc(w,x,y)
    ppo_loss=value_loss=entropy=ENTROPY_COEF=0
    args=NS(stage2_sym_loss_weight=20.)
    node=next(n for n in ast.walk(ast.parse(trainer.read_text())) if isinstance(n,ast.Assign) and 'stage2_sym_loss_weight' in ast.unparse(n.value) and ast.unparse(n.targets[0])=='loss')
    actual=eval(compile(ast.Expression(node.value),'loss','eval'))
    expected=sum(w[i]*(x[i].square().sum()+y[i].square().sum())/116 for i in range(2))+20*(y-mirror_actions(x)).square().sum()/58
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,(x,y)),torch.autograd.grad(expected,(x,y)))

def test_probe():
    a=torch.zeros(1,29)
    assert symmetric_flat_probe(lambda _:a,'cpu')['sym_probe_mse']==0
    a[0,13]=1
    m=symmetric_flat_probe(lambda _:a,'cpu')
    assert abs(m['sym_probe_mse']-2/29)<1e-7 and m['sym_probe_ankle_diff']==1
