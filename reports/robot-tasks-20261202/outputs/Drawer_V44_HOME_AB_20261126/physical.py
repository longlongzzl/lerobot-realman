"""Native V44 simulation and physical checks shared by both return policies."""
import hashlib
import itertools
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
import drawer_v24_env
from drawer_ppo_v24 import Agent, get_infos

ROOT = Path(__file__).resolve().parent
ENV = 'RM75OpenUpperDrawer-v24'
SHA = '1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
read = lambda name: json.loads((ROOT / name).read_text())
MODES = ('absolute', 'current_delta')

def make(n):
    cfg = read('env_config.json')
    env = gym.make(ENV, num_envs=n, obs_mode='rgb+segmentation', reward_mode='normalized_dense',
                   render_mode='sensors', sim_backend='physx_cuda', control_mode='pd_joint_target_delta_pos',
                   reconfiguration_freq=0, max_episode_steps=600, **cfg)
    return Flatten_Multi_RGBDObservationWrapper(env, rgb=True, depth=False, state=True)

def front_policy(env, obs):
    path = ROOT / 'legacy.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    agent = Agent('softmax', 2., env, sample_obs=obs, net_type='4', choice=10, tcl_choice=1,
                  device=torch.device('cuda'), z_detach=False, private_dim=9, search_entropy=0.,
                  act_type=1, critic_use_pi=True, roi_keys=('gripper','handle')).cuda()
    agent.load_state_dict(torch.load(path,map_location='cpu',weights_only=True), strict=True)
    return agent.requires_grad_(False).eval()

def front_action(agent, obs, info):
    inputs = dict(obs)
    for key in ('gripper','handle'):
        inputs['roi_bbox_0_'+key] = info['roi_bbox_0_'+key]
    return agent.get_action(inputs,private_state=get_infos(ENV,info),deterministic=True,alpha=1.)

class Physical:
    def __init__(self, env):
        self.env = env
        self.b = b = env.unwrapped
        self.device = b.device
        self.arm = b.agent.controller.controllers['arm']
        g = self.g = b.agent.controller.controllers['gripper']
        assert self.arm.config.use_target and self.arm.config.use_delta and abs(float(self.arm.config.upper)-.05)<1e-6
        assert g.config.use_delta and not g.config.use_target and abs(float(g.config.upper)-.05)<1e-6
        assert not g.config.interpolate and len(g.control_joint_indices)==1
        self.absolute = torch.zeros(b.num_envs,device=b.device,dtype=torch.bool)
        self.max_mapping_error = torch.zeros((),device=b.device)
        original = g.set_action
        def set_action(action):
            # The native mimic controller handles the entire V44 prefix and the current-delta branch.
            actual = g.qpos[:,g.control_joint_indices].clone()
            original(action)
            native_target = g._target_qpos[:,g.control_joint_indices]
            absolute_target = .455 * (action.clamp(-1,1)+1.)
            chosen = torch.where(self.absolute[:,None], absolute_target, native_target)
            g._target_qpos[:,g.control_joint_indices] = chosen
            g._target_qpos[:,g.mimic_joint_indices] = g._target_qpos[:,g.mimic_control_joint_indices]*g._multiplier[None,:]+g._offset[None,:]
            g.set_drive_targets(g._target_qpos)
            expected = torch.where(self.absolute[:,None],absolute_target,actual+.05*action.clamp(-1,1))
            self.max_mapping_error = torch.maximum(self.max_mapping_error,(expected-chosen).abs().max())
        g.set_action=set_action
        self.bounds=[]
        for box in read('GRIPPER_BOUNDS.json'):
            assert max(map(abs,box['origin_rpy']))<1e-8
            corners=np.array(list(itertools.product(*zip(*box['bounds']))))+box['origin_xyz']
            self.bounds.append((b.agent.robot.links_map[box['link']],torch.tensor(corners,dtype=torch.float32,device=b.device)))
        frame=list(itertools.product((-.0595,.0595),(0.,.1085),(0.,.112)))
        self.frame=torch.tensor(frame,device=b.device)
        self.bank={k:torch.as_tensor(v,device=b.device) for k,v in np.load(ROOT/'bank.npz').items()}

    def clearance(self):
        def height(link,points):
            row=link.pose.to_transformation_matrix()[:,2,:]
            return row[:,:3]@points.T + row[:,3:]
        low=torch.stack([height(l,c).amin(1) for l,c in self.bounds]).amin(0)
        return low-height(self.b.frame_link,self.frame).amax(1)

    def state(self):
        q=self.b.agent.robot.qpos[:,:7]
        return torch.cat((self.b._return_qpos-q, self.b._return_qpos-self.arm._target_qpos,
                          self.b.agent.robot.qvel[:,:7], self.g.qpos[:,self.g.control_joint_indices]),dim=1)

    def restore(self, picks):
        b=self.b
        bank=self.bank
        for art,prefix in ((b.agent.robot,'robot'),(b.door,'door')):
            q=bank[prefix+'_qpos'][picks]
            art.set_pose(Pose.create(bank[prefix+'_pose'][picks]))
            art.set_qpos(q); art.set_qvel(torch.zeros_like(q))
        b.scene._gpu_apply_all()
        b.scene.px.gpu_update_articulation_kinematics()
        b.scene._gpu_fetch_all()
        b.agent.controller.reset()
        b._return_qpos.copy_(bank['home_qpos'][picks])
        self.absolute.zero_()
        action=torch.zeros((b.num_envs,8),device=b.device)
        # Both groups settle under exactly the same native controller before the A/B handoff.
        for _ in range(15):
            current=self.g.qpos[:,self.g.control_joint_indices].flatten()
            action[:,-1]=((bank['gripper_drive_target'][picks].reshape(-1)-current)/.05).clamp(-1,1)
            b._step_action(action)
        b._strict_episode_contacts.zero_()
        b._strict_step_contacts.zero_()
        return self.state()

    def metrics(self):
        b=self.b
        e=(b.agent.robot.qpos[:,:7]-b._return_qpos).abs()
        gap=b._finger_gap()
        ext=b._drawer_extension()
        speed=b.agent.robot.qvel[:,:7].norm(dim=1)
        clear=self.clearance()
        force=b._peak_handle_force
        contact=b._strict_step_contacts.any(0)
        dist=(b._pad_mid()-b._get_handle_query_pos()).norm(dim=1)
        return dict(mean=e.mean(1),error=e.amax(1),speed=speed,gap=gap,clear=clear,ext=ext,force=force,contact=contact,dist=dist)

def is_home(m):
    return ((m['error']<=.15)&(m['speed']<=.25)&(m['gap']>=.080)&(m['clear']>=.010)&
            (m['ext']>=.060)&(m['force']<.5)&~m['contact']&(m['dist']>=.060))

def reward(m,previous):
    # Scored from measured joint positions, finger separation and contact, in both action modes.
    progress=(previous-m['mean']).clamp(-.1,.1)
    opening=((m['gap']-.025)/.057).clamp(0,1)
    return (20*progress - 2*m['mean'] - .45*m['error'] + .7*opening
            - .09*m['speed'].clamp(max=4) - 2*m['contact'].float()
            - .3*(m['force']>=.5).float() - .4*(m['clear']<.010).float()
            + .4*is_home(m).float())

