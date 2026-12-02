import itertools
import json
from pathlib import Path
import numpy as np
import torch
import sapien
import gymnasium as gym
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.articulation_builder import ArticulationBuilder
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from physical import ROOT, ENV, Physical, read
import drawer_v24_env

def free_cabinet(mass):
    original=ArticulationBuilder.build
    cls=drawer_v24_env.RM75OpenUpperDrawerV24Env
    original_load=cls._load_scene
    def friction_material():
        return sapien.physx.PhysxMaterial(.5,.5,0.)
    def build(builder,name=None,fix_root_link=None,build_mimic_joints=True):
        cabinet=bool(name and name.startswith('door-'))
        obj=original(builder,name=name,fix_root_link=False if cabinet else fix_root_link,build_mimic_joints=build_mimic_joints)
        if cabinet:
            material=friction_material()
            for art in obj._objs:
                root=art.root
                new_mass=mass-sum(v.mass for v in art.links if not v.is_root)
                assert new_mass>0
                inertia=root.inertia*(new_mass/root.mass)
                root.set_mass(new_mass);root.set_inertia(inertia)
                for link in art.links:
                    for shape in link.get_collision_shapes():shape.set_physical_material(material)
                assert abs(sum(v.mass for v in art.links)-mass)<1e-4
        return obj
    def load(env,options):
        original_load(env,options)
        material=friction_material()
        for body in env.table_scene.table._bodies:
            for shape in body.get_collision_shapes():shape.set_physical_material(material)
    ArticulationBuilder.build=build
    cls._load_scene=load

def make_scene(n,record=False):
    cfg=read('env_config.json')
    if record:
        cfg['human_render_camera_configs']=dict(width=224,height=160,fov=.85,pose=sapien_utils.look_at([.62,-.44,.54],[.16,.19,.23]))
    env=gym.make(ENV,num_envs=n,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                 render_mode='rgb_array' if record else 'sensors',sim_backend='physx_cuda',
                 control_mode='pd_joint_target_delta_pos',reconfiguration_freq=0,max_episode_steps=600,**cfg)
    return Flatten_Multi_RGBDObservationWrapper(env,rgb=True,depth=False,state=True)

def root_pose(p):
    return p.b.frame_link.pose.raw_pose.clone()

def pose_delta(a,b):
    dist=(a[:,:3]-b[:,:3]).norm(dim=1)
    # Use the vector part of q1^-1*q2; handles sign-equivalent unit quaternions.
    x,y=a[:,3:],b[:,3:]
    v=x[:,:1]*y[:,1:]-y[:,:1]*x[:,1:]-torch.cross(x[:,1:],y[:,1:],dim=1)
    angle=2*torch.atan2(v.norm(dim=1),(x*y).sum(1).abs().clamp_min(1e-8))
    return dist,angle

class Score:
    """Observation-only monitor; its phase is used in rewards and scoring, never in actor inputs."""
    def __init__(self,p,opened=None,released=None):
        n=p.b.num_envs
        self.origin=root_pose(p);self.hold=torch.zeros(n,dtype=torch.long,device=p.device)
        z=torch.zeros_like(self.hold,dtype=torch.bool)
        self.opened=z.clone() if opened is None else opened.clone()
        self.released=z.clone() if released is None else released.clone()
        self.grasp=self.opened.clone();self.ever=z.clone();self.bad=z.clone();self.moved=z.clone()
        self.ref_ext=p.b._drawer_extension().clone()
        self.release_root=self.origin.clone()
        self.previous=(p.b.agent.robot.qpos[:,:7]-p.b._return_qpos).abs().mean(1)
        self.prev_tcp=p.b.agent.tcp_pos.clone()
        self.prev_base=self.origin[:,:3].clone()
        self.peaks={k:torch.zeros(n,device=p.device) for k in ('base','angle','lift','rail','force','tcp','arm','rail_slide','open_force','open_rail','release_base','release_angle','release_lift')}
    def step(self,p,info):
        m=p.metrics();pos=root_pose(p);dis,ang=pose_delta(pos,self.origin)
        up=(pos[:,2]-self.origin[:,2]).clamp_min(0)
        rail_v=p.b._drawer_velocity().abs()
        tcp=(p.b.agent.tcp_pos-self.prev_tcp).norm(dim=1)*20
        self.prev_tcp=p.b.agent.tcp_pos.clone()
        self.grasp |= info['handle_grasped']
        self.opened |= self.grasp & (m['ext']>=.060)
        clean=(self.opened & ~info['handle_grasped'] & (m['force']<.5)&(m['dist']>=.060)&(m['gap']>=.025))
        first=clean & ~self.released
        self.ref_ext=torch.where(first,m['ext'],self.ref_ext)
        self.release_root=torch.where(first[:,None],pos,self.release_root)
        self.released |= clean
        post=self.released
        return_base,return_angle=pose_delta(pos,self.release_root)
        return_lift=(pos[:,2]-self.release_root[:,2]).clamp_min(0)
        drift=(m['ext']-self.ref_ext).abs()
        self.moved |= (dis>.010)|(up>.005)|(ang>np.deg2rad(3))
        self.bad |= self.moved | info['forbidden_contact_once'] | (post&((drift>.010)|(rail_v>.10)|(m['force']>=.5)))
        ok=(post & ~self.bad & (m['error']<=.15)&(m['speed']<=.25)&(m['gap']>=.080)&
            (m['clear']>=.010)&(m['ext']>=.060)&(m['dist']>=.060)&(rail_v<=.025))
        self.hold=torch.where(ok,self.hold+1,0);self.ever |= self.hold>=10
        for k,v in dict(base=dis,angle=ang,lift=up,rail=post*rail_v,force=post*m['force'],tcp=post*tcp,
                         arm=post*m['speed'],rail_slide=post*drift,open_force=self.opened*m['force'],open_rail=self.opened*rail_v,release_base=post*return_base,
                         release_angle=post*return_angle,release_lift=post*return_lift).items():
            self.peaks[k]=torch.maximum(self.peaks[k],v)
        progress=(self.previous-m['mean']).clamp(-.08,.08);self.previous=m['mean']
        # Slow motion and measured disturbance earn a cost even if the final pose looks good.
        body_cost=(dis/.010).clamp(max=5)*.16+(up/.005).clamp(max=5)*.18+(ang/.05236).clamp(max=5)*.08
        base_speed=(pos[:,:3]-self.prev_base).norm(dim=1)*20
        self.prev_base=pos[:,:3].clone()
        # Approach and pull can already displace the unbolted cabinet.
        body_cost += .55*(dis/.010).clamp(max=5) + .30*(base_speed/.05).clamp(max=4)
        body_cost += .45*(ang/.05236).clamp(max=4)+.45*(up/.005).clamp(max=4)
        body_cost += .48*((m['force']-8)/8).clamp(0,5)+.35*((p.b._peak_lateral_force-4)/4).clamp(0,4)
        body_cost += .55*(m['dist']<.12)*((tcp-.12)/.12).clamp(0,3)
        movement=((tcp-.12).clamp_min(0)*2 + (m['speed']-.7).clamp_min(0)*.40)
        disturbance=(rail_v/.10).clamp(max=5)*.22 + (drift/.010).clamp(max=5)*.30
        release_reward=.8*(m['gap']/.080).clamp(0,1)+.45*(m['dist']/.060).clamp(0,1)-.18*(m['force']/3).clamp(max=5)-movement
        home_reward=12*progress-2.2*m['mean']-.6*m['error']+.55*(m['gap']/.080).clamp(0,1)+.55*ok.float()-movement-disturbance-.35*(m['force']/.5).clamp(max=5)
        return m,torch.where(post,home_reward,release_reward)-body_cost-1.5*m['contact'].float(),body_cost

def sensor_obs(env):
    b=env.unwrapped
    info=b.get_info()
    raw=b.get_obs(info)
    for index,camera in enumerate(raw['sensor_data'].values()):
        for name,box in camera.get('roi_bboxes',{}).items():
            info[f'roi_bbox_{index}_{name}']=box
    assert all('roi_bbox_0_'+k in info for k in ('gripper','handle'))
    return env.observation(raw),info

def inputs(obs,info):
    o=dict(obs)
    for k in ('gripper','handle'):o['roi_bbox_0_'+k]=info['roi_bbox_0_'+k]
    return o

@torch.no_grad()
def features(agent,obs,info):
    _,f=agent.feature_net(inputs(obs,info),roi_pred_weight=1.)
    return torch.cat((f['state'],agent.private_state_fc(agent.img_proj(f['rgb_0']))),-1)


def live_grip(p):
    controller=p.b.agent.controller.controllers['gripper']
    assert controller is p.g and p.b.agent.controller.controllers['arm'] is p.arm
    return controller.qpos[:,controller.control_joint_indices].clone()

def mapping_error(p,before,action):
    controller=p.b.agent.controller.controllers['gripper']
    assert controller is p.g
    command=action[:,-1:].clamp(-1,1)
    expected=torch.where(p.absolute[:,None],.455*(1+command),before+.05*command)
    actual=controller._target_qpos[:,controller.control_joint_indices]
    return (expected-actual).abs().amax()
