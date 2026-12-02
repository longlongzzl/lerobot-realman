"""Fleet8: task/controller ablations; identical observations and RGB/PPO network."""
import os
import torch
from reflong_grasp_reward import grasp_reward
from pick_carry_home_reward import CarryHomeTracker,home_bonus
from mani_skill.utils.registration import register_env
from mani_skill.agents.robots.realman.realman_with_gripper import RM75Robot
from grasp_only import RM75GraspOnlyEnv

CONTROL = os.environ['FLEET_CONTROL']
REWARD = os.environ['FLEET_REWARD']
assert CONTROL == 'absolute'
assert REWARD in ('reference', 'reference_noloss', 'simple_pad', 'simple', 'events', 'guided', 'open_guided', 'contact_heavy', 'pick_carry_home')
_configs = RM75Robot._controller_configs.fget


def controller_configs(self):
    configs = _configs(self)
    g = configs['pd_joint_target_delta_pos']['gripper']
    assert g.use_delta and not g.use_target
    if CONTROL == 'absolute':
        g.use_delta = False
        g.lower, g.upper = 0.0, 0.91
    return configs


RM75Robot._controller_configs = property(controller_configs)


@register_env('RM75PickCubeFleet8-v1', max_episode_steps=320)
class PickCubeFleet8(RM75GraspOnlyEnv):
    def _ensure_carry_home(self):
        if hasattr(self,'_carry_home'):
            return
        self._carry_home=CarryHomeTracker(self.num_envs,self.device)
        self._episode_home=self.rest_qpos[:7].expand(self.num_envs,-1).clone()
        self._pending_home=torch.ones(self.num_envs,device=self.device,dtype=torch.bool)

    def _carry_home_error(self, actual):
        self._ensure_carry_home()
        self._episode_home.copy_(torch.where(self._pending_home[:,None],actual,self._episode_home))
        self._pending_home.zero_()
        return actual-self._episode_home

    def _evaluate_carry_home(self,info):
        actual=self.agent.robot.get_qpos()[:,:7]
        error=self._carry_home_error(actual)
        error_l2=error.norm(dim=-1)
        speed=self.agent.robot.get_qvel()[:,:7].abs().amax(dim=-1)
        tick=self._elapsed_steps
        stable_pair=info['grasp_bilateral_contact']&(info['grasp_hold_steps']>=3)&~info['touching_table']
        height=self.cube_a.pose.p[:,2]-self.cube_half_sizes
        lifted_now=stable_pair&(height>.04)&(info['grasp_lift_hold_steps']>=10)
        at_home=lifted_now&(error_l2<.20)&(speed<.20)
        current,ever,event=self._carry_home.update(tick,at_home)
        info.update(success=current.clone(),home_current=current,home_success_ever=ever,
                    home_event=event,home_stable_pair=stable_pair,
                    home_height=height,home_error_l2=error_l2,home_error_mean=error.abs().mean(dim=-1),
                    home_arm_speed=speed)


    def _ensure_retry(self):
        if hasattr(self, '_retry_tick'):
            return
        z = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._retry_tick = z.clone()
        self._empty_steps = z.clone()
        self._failed_close = z.bool()
        self._opened_after_failure = z.bool()
        self._regrasped = z.bool()
        self._pair_previous = z.bool()

    def _reset_release_state(self, env_idx):
        super()._reset_release_state(env_idx)
        self._ensure_retry()
        for name in ('_retry_tick', '_empty_steps', '_failed_close',
                     '_opened_after_failure', '_regrasped', '_pair_previous'):
            getattr(self, name)[env_idx] = 0

        self._ensure_carry_home()
        self._carry_home.reset(env_idx)
        self._pending_home[env_idx]=True

    def evaluate(self):
        info = super().evaluate()
        self._ensure_retry()
        tick = self._elapsed_steps
        fresh = tick > self._retry_tick
        pair = info['grasp_bilateral_contact']
        g = self.agent.controller.controllers['gripper']
        closed = (g.qpos[:, g.control_joint_indices].flatten() / .91).clamp(0, 1)
        center = (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p) * .5
        near = torch.linalg.norm(center - self.cube_a.pose.p, dim=-1) < .06
        empty = (closed > .65) & ~pair & near & ~info['lift_ever']
        self._empty_steps = torch.where(fresh, torch.where(empty, self._empty_steps + 1, 0), self._empty_steps)
        self._failed_close |= fresh & (self._empty_steps >= 5)
        self._opened_after_failure |= fresh & self._failed_close & (closed < .25)
        self._regrasped |= fresh & self._opened_after_failure & (info['grasp_hold_steps'] >= 3)
        lost = fresh & self._pair_previous & ~pair & ~info['lift_ever']
        self._pair_previous = torch.where(fresh, pair, self._pair_previous)
        self._retry_tick = torch.where(fresh, tick, self._retry_tick)
        info.update(retry_failed_close=self._failed_close.clone(),
                    retry_opened=self._opened_after_failure.clone(),
                    retry_regrasped=self._regrasped.clone(), retry_loss_event=lost,
                    current_lift_hold=pair & info['is_cubeA_lifted'])
        self._evaluate_carry_home(info)
        return info

    def compute_dense_reward(self, obs, action, info):
        if REWARD == 'pick_carry_home':
            distance = (self.agent.tcp.pose.p - self.cube_a.pose.p).norm(dim=-1)
            height = self.cube_a.pose.p[:, 2] - self.cube_half_sizes
            home=home_bonus(info['home_stable_pair'],height,info['home_error_mean'],info['home_event'])
            return grasp_reward(info,distance,height)+home
        if REWARD in ('reference', 'reference_noloss'):
            reward = RM75GraspOnlyEnv.compute_dense_reward(self, obs, action, info)
            if REWARD == 'reference_noloss':
                reward += 1.5 * info['grasp_lost_before_lift'].float()
            return reward
        distance = torch.linalg.norm(self.agent.tcp.pose.p - self.cube_a.pose.p, dim=-1)
        if REWARD == 'simple_pad':
            center = (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p) * .5
            distance = torch.linalg.norm(center - self.cube_a.pose.p, dim=-1)
        pair = info['grasp_bilateral_contact'].float()
        lift = ((self.cube_a.pose.p[:, 2] - self.cube_half_sizes) / .04).clamp(0, 1)
        reward = 1 - torch.tanh(5 * distance) + 2 * pair + 3 * pair * lift
        if REWARD == 'contact_heavy':
            reward += 2 * pair + 3 * pair * lift
        reward -= 2 * info['touching_table'].float()
        if REWARD == 'events':
            reward += 4 * info['grasp_event'].float() + 8 * info['lift_event'].float()
        elif REWARD in ('guided', 'open_guided'):
            # Reference-shaped guidance, without event/history rewards. Taper the
            # open term within the capture zone so remaining open cannot earn it.
            center = (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p) * .5
            d = torch.linalg.norm(center - self.cube_a.pose.p, dim=-1)
            align = torch.exp(-(d / .045).square())
            capture = torch.exp(-(d / .022).square())
            opening = self._compute_gripper_open_reward()
            closed = (1 - opening).clamp(0, 1)
            guidance = .75 * align * (1 - capture) * opening
            if REWARD == 'guided':
                guidance += .6 * capture * closed
            guidance -= .35 * (1 - capture) * closed
            reward += (~info['is_cubeA_grasped']).float() * guidance
        return reward

    def compute_normalized_dense_reward(self, obs, action, info):
        denominator = 12. if REWARD in ('reference', 'reference_noloss') else 11. if REWARD == 'contact_heavy' else 6.
        return self.compute_dense_reward(obs, action, info) / denominator
