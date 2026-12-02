"""Candidate: conservative reset rejection and terminal safe-handle reach."""
import torch
from mani_skill.utils.registration import register_env
from .RM75_reach_handle_v14 import RM75ReachHandleEnv

TASK_ID='RM75ReachHandle-v15'

@register_env(TASK_ID,max_episode_steps=200)
class RM75ReachHandleV15Env(RM75ReachHandleEnv):
    def reset(self,seed=None,options=None):
        # Installed BaseEnv resets its mask to all ones before controller.reset,
        # which otherwise discards targets for NON-reset environments too.
        saved={};keep=None
        ids=(options or {}).get('env_idx')
        if ids is not None and hasattr(self,'agent') and len(ids)<self.num_envs:
            keep=torch.ones(self.num_envs,device=self.device,dtype=torch.bool)
            keep[torch.as_tensor(ids,device=self.device,dtype=torch.long)]=False
            for name,controller in self.agent.controller.controllers.items():
                for attr in ('_start_qpos','_target_qpos','_step_size'):
                    value=getattr(controller,attr,None)
                    if torch.is_tensor(value) and value.shape[0]==self.num_envs:
                        saved[(name,attr)]=value.clone()
        obs,info=super().reset(seed=seed,options=options)
        if saved:
            for (name,attr),value in saved.items():
                getattr(self.agent.controller.controllers[name],attr)[keep]=value[keep]
            # Return observations after restoring controller state, not before.
            reconfigure=info.get('reconfigure',False)
            info=self.get_info();obs=self.get_obs(info)
            info=self._append_visual_info(obs,info);info['reconfigure']=reconfigure
        return obs,info

    def _clearance(self):
        # Conservative geometric rejection, NOT a claimed exact collision test.
        # Link-origin spheres plus points along arm segments cover starts that
        # previously intersected the door slab. Physical tests are still needed.
        links=[x for x in self.agent.robot.links if self._name(x) not in ('base_link','gripper_tcp')]
        points=torch.stack([x.pose.p for x in links],1)
        radii=torch.tensor([.075 if self._name(x).startswith('link_') else .060 for x in links],device=self.device)
        transform=self.door_link.pose.to_transformation_matrix()
        local=(transform[:,:3,:3].transpose(1,2)@(points-transform[:,None,:3,3]).transpose(1,2)).transpose(1,2)
        lo=torch.as_tensor(self.panel_lo,device=self.device,dtype=points.dtype)
        hi=torch.as_tensor(self.panel_hi,device=self.device,dtype=points.dtype)
        separation=torch.maximum(torch.maximum(lo-local,local-hi),torch.zeros_like(local)).norm(dim=-1)-radii
        return separation.amin(-1)

    def _initialize_episode(self,env_idx,options):
        original_mask=self.scene._reset_mask.clone()
        pending=env_idx.long().flatten()
        if not hasattr(self,'reset_draws'):
            self.reset_draws=torch.zeros(self.num_envs,device=self.device,dtype=torch.int32)
        self.reset_draws[pending]=0
        try:
            for _ in range(64):
                self.scene._reset_mask.zero_();self.scene._reset_mask[pending]=True
                super()._initialize_episode(pending,options)
                self.reset_draws[pending]+=1
                # Retain original +/-7.5cm sampling support; reject unsafe poses.
                good=(self._clearance()>.01)&((self.agent.tcp_pos-self._get_handle_query_pos()).norm(dim=-1)>.18)
                pending=pending[~good[pending]]
                if pending.numel()==0:break
            if pending.numel():raise RuntimeError('Safe reset sampling exhausted; refusing unsafe start')
        finally:
            self.scene._reset_mask.copy_(original_mask)

    def evaluate(self):
        info=super().evaluate()
        info['reset_draws']=self.reset_draws.clone()
        return info

    def compute_dense_reward(self,obs,action,info):
        reward=super().compute_dense_reward(obs,action,info)
        # gamma=.95: any endless nonterminal proximity stream is <=20.
        # Terminal reward 25 therefore does not favor delaying a safe touch.
        extra=24.*info['success'].float()
        info['reach_reward_terms']['handle_contact']+=extra
        return reward+extra
