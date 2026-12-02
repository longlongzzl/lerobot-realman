"""V18 positive objective + V19 substep contact sensing, without hard failure."""
from pathlib import Path
import math
import torch
from mani_skill.utils.registration import register_env
from drawer_v18_env import RM75OpenUpperDrawerV18Env as V18
from drawer_v19_env import RM75OpenUpperDrawerV19Env as V19


@register_env('RM75OpenUpperDrawer-v20', max_episode_steps=120)
class RM75OpenUpperDrawerV20Env(V19):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'

    def __init__(self, *args, contact_penalty_raw=12.0, **kwargs):
        if not math.isfinite(float(contact_penalty_raw)) or float(contact_penalty_raw) <= 0:
            raise ValueError('contact_penalty_raw must be finite and positive')
        self.contact_penalty_raw = float(contact_penalty_raw)
        super().__init__(*args, **kwargs)

    def evaluate(self):
        # Deliberately bypass V19's permanent failure/success invalidation.
        # Grasp, progress and physical opening are again the V18/V1 meanings.
        info = V18.evaluate(self)
        contact = self._strict_step_contacts.any(dim=0).clone()
        contact_once = self._strict_episode_contacts.any(dim=0).clone()
        self._native_open_success_once |= info['success']
        info.update(
            native_open_success=info['success'].clone(),
            native_open_success_once=info['success_once'].clone(),
            forbidden_contact=contact,
            forbidden_contact_once=contact_once,
            arm_contact_once=self._strict_episode_contacts[0].clone(),
            crossbar_contact_once=self._strict_episode_contacts[1].clone(),
            gripper_body_contact_once=self._strict_episode_contacts[2].clone(),
            arm_contact_this_step=self._strict_step_contacts[0].clone(),
            crossbar_contact_this_step=self._strict_step_contacts[1].clone(),
            body_contact_this_step=self._strict_step_contacts[2].clone(),
            # Diagnostic only: NEVER gates the positive learning objective.
            collision_free_success=info['success'] & ~contact_once,
            collision_free_success_once=info['success_once'] & ~contact_once,
        )
        return info

    def compute_dense_reward(self, obs, action, info):
        original = V18.compute_dense_reward(self, obs, action, info)
        legacy_cost = info['forbidden_contact_penalty_raw'].clone()
        cost = self.contact_penalty_raw * info['forbidden_contact'].float()
        # Replace the old 1/2-point collision cost, not add two penalties.
        # Subtract AFTER the original success reward override. No force bands,
        # link-count multiplier, cumulative penalty, or episode-long gating.
        reward = original + legacy_cost - cost
        info['legacy_contact_penalty_raw'] = legacy_cost
        info['forbidden_contact_penalty_raw'] = cost
        info['reward_all_drawer_collision'] = -cost
        info['reward_extra_collision'] = -cost - info['reward_arm_collision']
        info['extra_contact_penalty_raw'] = -info['reward_extra_collision']
        info['reward_collision_penalty'] = -cost
        info['reward_v20_final_raw'] = reward.clone()
        return reward

    def step(self, action):
        # No early reset on contact OR physical success. TimeLimit still ends
        # the normal 120-step episode. The policy can recover after contact.
        obs, reward, terminated, truncated, info = V18.step(self, action)
        return obs, reward, torch.zeros_like(terminated), truncated, info
