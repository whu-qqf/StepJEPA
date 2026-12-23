import ast
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import torch

root = Path(__file__).resolve().parents[1]
base = root / 'stepjepa'

def original(path):
    return subprocess.check_output(['git','show','0bbe01d:stepjepa/'+path],cwd=root).decode()

def load(path, names, **ns):
    t = ast.parse((base/path).read_text())
    t.body = [n for n in t.body if getattr(n,'name',None) in names]
    ns.update(torch=torch,ManagerBasedRLEnv=object)
    exec(compile(t,path,'exec'),ns)
    return NS(**ns)

def sampler(code):
    ns={}
    exec(code,ns)
    return ns['CoverageSampler']

Sampler=sampler((base/'fpm/straight.py').read_text())

def term(n):
    return NS(vel_command_b=torch.zeros(n,3),time_left=torch.full((n,),8.),
              **{f'is_{k}_env':torch.ones(n,dtype=torch.bool) for k in ['turning','standing','heading']})

def test_d():
    assert (base/'fpm/env_cfg.py').read_text()==original('fpm/env_cfg.py')
    flat=torch.arange(4096)%2==0
    results=[]
    for cls in [sampler(original('fpm/straight.py')),Sampler]:
        torch.manual_seed(411)
        t=term(len(flat))
        s=cls(flat)
        s.resample(t,torch.arange(len(flat)))
        results.append([s.category, *vars(t).values(),torch.get_rng_state()])
    for a,b in zip(*results):
        assert torch.equal(a,b)

def test_distributions():
    torch.manual_seed(411)
    n=120000
    flat=torch.arange(n*2)<n
    s=Sampler(flat)
    ids=torch.arange(len(flat))
    t=term(len(ids))
    for last,expected in [(0,[0,.2,.3,.2,.3,0,0]),(2,[.4,.1,0,.1,.3,.1,0]),(6,[.35,1/7,1.5/7,1/7,.1125,.0375,0])]:
        s.last_category.fill_(last)
        s.resample(t,ids,transition=True)
        cat=s.category
        assert ((t.time_left[flat]>=3)&(t.time_left[flat]<=7)).all()
        assert (t.time_left[~flat]==8).all()
        assert (t.vel_command_b[flat & (cat!=6),1:]==0).all()
        assert not (t.is_heading_env | t.is_standing_env | t.is_turning_env)[flat & (cat>0)].any()
        expected=(torch.tensor(expected)+torch.tensor([.15,.10,.15,.10,.30,.10,.10]))*.5
        torch.testing.assert_close(cat[flat].bincount()/n,expected,atol=.006,rtol=0)
        torch.testing.assert_close((cat[~flat]-7).bincount()/n,torch.tensor([.10,.02,.15,.73]),atol=.006,rtol=0)

def test_fine():
    reward=load('fpm/mdp/rewards.py',['track_lin_vel_xy_fine_exp']).track_lin_vel_xy_fine_exp
    cmd=torch.tensor([[0.,0.,0.],[0.,0.,.3],[.18,0.,0.],[.18,0.,0.]])
    vel=torch.zeros_like(cmd)
    vel[-1,0]=.18
    env=NS(scene={'robot':NS(data=NS(root_lin_vel_b=vel))},command_manager=NS(get_command=lambda _:cmd))
    torch.testing.assert_close(reward(env,'v',.15),torch.tensor([0.,0.,math.exp(-1.44),1.]))

class Parent:
    def reset(self, ids):
        self._resample_command(ids)
    def _update_command(self):
        pass

def test_window():
    cls=load('fpm/mdp/commands.py',['StraightCoverageCommand'],TurnInPlaceVelocityCommand=Parent).StraightCoverageCommand
    t=object.__new__(cls)
    t.__dict__.update(vars(term(2)))
    t.ids=torch.arange(2)
    t.history=torch.zeros(101,2,3)
    t.seg_age=torch.zeros(2,dtype=torch.long)
    t.cursor,t.history_step=0,-1
    t.sampler=Sampler(torch.ones(2,dtype=torch.bool))
    t.low_speed_rewards=True
    data=NS(root_pos_w=torch.zeros(2,3),heading_w=torch.tensor([math.pi-.01,math.pi/2]))
    env=t._env=NS(scene={'robot':NS(data=data)})
    t.reset()
    t.vel_command_b[:]=torch.tensor([.18,0,0])
    data.heading_w[0]=-math.pi+.01
    for i in range(1,102):
        env.common_step_counter=i
        data.root_pos_w[1,0]=.01*i
        t._update_command()
        h,y,mask=t.straight_drift_terms(env)
        t.straight_drift_terms(env)
        assert (t.seg_age==i).all() and (mask==(i>=10)).all()
        assert abs(h[0]-(.02 if i<=100 else 0))<1e-6
        assert abs(y[1]+.01*min(i,100))<1e-6
    for resample in [t._resample_command,t.reset]:
        other=t.history[:,1].clone()
        data.root_pos_w[0,1]+=10
        resample(torch.tensor([0]))
        assert torch.equal(other,t.history[:,1]) and t.seg_age.tolist()==[0,101]
        assert t.history[t.cursor,0,1]==data.root_pos_w[0,1]

def test_bc():
    bc=load('scripts/train_bev_sru_guidewalk.py',['weighted_bc']).weighted_bc
    x=torch.tensor([[1.],[3.]],requires_grad=True)
    y=torch.tensor([[2.],[4.]],requires_grad=True)
    w=torch.tensor([.5,2.])
    loss=bc(w,x,y)
    assert loss==(.5*5+2*25)/4
    loss.backward()
    assert torch.equal(x.grad[:,0],x[:,0]*w/2) and torch.equal(y.grad[:,0],y[:,0]*w/2)
    assert bc(torch.full_like(w,2.),x,y)==x.square().mean()+y.square().mean()
