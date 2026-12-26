import argparse
import traceback
from copy import deepcopy
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
app=AppLauncher(args).app

try:
    import torch
    import numpy as np
    from flat_metrics import D, OUT, CASES, FIELDS, CKPT, PROFILE, metrics, summarize
    from common import make_env_and_policy
    from fpm.guidewalk_policy import load_guidewalk_student
    from fpm.terrains import TRAINING_TERRAINS_CFG
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg

    class TestCommand(UniformVelocityCommand):
        def __init__(self,cfg,env):
            super().__init__(cfg,env)
            self.speed=self.vel_command_b.new_tensor([v for _,v in CASES]*32)
            self.restart=torch.tensor([m=='restart' for m,_ in CASES]*32,device=self.device)
            self.goal=torch.tensor([m=='goal' for m,_ in CASES]*32,device=self.device)
            self.profile=self.speed.new_tensor(PROFILE) if CASES[0][0]=='multispeed' else None

        def _resample_command(self,env_ids):
            self.vel_command_b[env_ids]=0
            self.vel_command_b[env_ids,0]=self.speed[env_ids]*(~self.restart[env_ids])

        def _update_command(self):
            k=self._env.episode_length_buf
            if self.profile is not None:
                self.vel_command_b[:,0]=self.profile[k.clamp_max(1499)]
                return
            stop=self.restart & ((k<100) | ((k>=600)&(k<850)))
            xy=self.robot.data.root_pos_w[:,:2]-self._env.scene.env_origins[:,:2]
            dx,dy=4-xy[:,0],-xy[:,1]
            h=self.robot.data.heading_w
            err=torch.atan2(dy,dx)-h
            w=(2*torch.atan2(err.sin(),err.cos())).clamp(-1,1)
            v=(2*(dx*h.cos()+dy*h.sin())).clamp_min(0).minimum(self.speed)
            self.vel_command_b[:,0]=torch.where(self.goal,v,self.speed*(~stop))
            self.vel_command_b[:,2]=torch.where(self.goal,w,0.)
            self.vel_command_b[self.goal & (torch.hypot(dx,dy)<=.4)]=0.

    task='FPM-G1-Play-v0'
    cfg=load_cfg_from_registry(task,'env_cfg_entry_point')
    agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
    cfg.seed=agent.seed=611
    cfg.scene.num_envs=len(CASES)*32
    cfg.curriculum.gravity_offset_level=cfg.curriculum.terrain_levels=None
    gen=deepcopy(TRAINING_TERRAINS_CFG)
    gen.sub_terrains={'flat':gen.sub_terrains['flat']}
    gen.sub_terrains['flat'].proportion=1.
    gen.size=(30.,30.)
    gen.num_rows=gen.num_cols=1
    gen.seed=611
    cfg.scene.terrain.terrain_generator=gen
    cfg.scene.terrain.max_init_terrain_level=0
    cfg.events.default_joint_pos_offset=None
    for key in ('pose_range','velocity_range'):
        p=cfg.events.reset_base.params[key]
        cfg.events.reset_base.params[key]={a:(0.,0.) for a in p}
    cfg.events.reset_robot_joints.params['velocity_range']=(0.,0.)
    cfg.commands.base_velocity=UniformVelocityCommandCfg(class_type=TestCommand,asset_name='robot',
        resampling_time_range=(1e9,1e9),ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.,.30),lin_vel_y=(0.,0.),ang_vel_z=(-1.,1.)),
        rel_standing_envs=0.,rel_heading_envs=0.,heading_command=False,debug_vis=False)
    checkpoint_meta = torch.load(CKPT, map_location='cpu', weights_only=True)
    env,_,_=make_env_and_policy(task,cfg,agent,str(D/'source/stepjepa/weights/wys_teacher/model_30000.pt'),
        args.device,bev_checkpoint=str(D/'source/deploy/stepjepa/weights/bev_sru_checkpoint.pt'),
        closed_loop_mode=checkpoint_meta['mode'],wys_actor_encoding=True,
        equivariant_fpm=bool(checkpoint_meta.get('equivariant_fpm', False)))
    env.evaluation_occlusion=0
    env.cached=None
    obs,_=env.reset()
    env.depth_term._num_delayed_frames.fill_(1)
    u=env.unwrapped
    assert abs(u.step_dt-.02)<1e-6
    student=load_guidewalk_student(checkpoint_meta['mode'],CKPT,obs,env.num_actions,env.device)
    assert student.equivariant_actor == bool(checkpoint_meta.get('equivariant_actor', False))
    robot=u.scene['robot']
    ankles=[robot.joint_names.index(s+'_ankle_pitch_joint') for s in ('left','right')]
    r=robot.data
    torch.testing.assert_close(r.joint_pos,r.default_joint_pos,atol=1e-5,rtol=0.)
    term=u.command_manager.get_term('base_velocity')
    data=[]
    with torch.inference_mode():
        for step in range(1500):
            action=student.act_inference(obs)
            cmd=obs['student'][:,96:99]
            xy=r.root_pos_w[:,:2]-u.scene.env_origins[:,:2]
            reached=term.goal & (torch.hypot(4-xy[:,0],xy[:,1])<=.4)
            q=r.default_joint_pos+.25*action
            lo,hi=r.joint_pos_limits.unbind(-1)
            outside=(q<lo)|(q>hi)
            dq=r.joint_vel.abs()
            frame=torch.cat((xy,r.heading_w[:,None],r.root_lin_vel_b[:,:2],cmd,
                             outside[:,ankles],dq.amax(1,keepdim=True),
                             (dq/r.joint_vel_limits).amax(1,keepdim=True),outside.any(1,keepdim=True)),1)
            obs,_,done,_=env.step(action)
            status=torch.where(reached,1,torch.where(u.termination_manager.get_term('nan_state'),2,
                               torch.where(done.reshape(-1).bool(),3,0)))
            data.append(torch.cat((frame,status[:,None]),1))
            if (step+1)%250==0:
                print('[FLAT]',step+1,flush=True)
        arr=torch.stack(data).cpu().numpy()
    env.close()
    np.savez_compressed(OUT/'isaac.npz',frames=arr,fields=FIELDS+['status'])
    rows=[]
    for i,(mode,speed) in enumerate(CASES*32):
        end=np.flatnonzero(arr[:,i,-1])
        n=int(end[0]+1) if len(end) else len(arr)
        reason=['duration','reached','nan_state','bad_orientation'][int(arr[n-1,i,-1])]
        rows.append(metrics(arr[:n,i,:-1],'isaac',mode,speed,i//len(CASES),reason))
    summarize(rows,'isaac')
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()
