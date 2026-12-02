"""Posture-free ablation: native V1 task reward minus current contact cost."""
from pathlib import Path
import torch
from mani_skill.utils.registration import register_env
from drawer_v21_env import RM75OpenUpperDrawerV21Env
from drawer_v1_snapshot import RM75OpenUpperDrawerEnv as V1


@register_env('RM75OpenUpperDrawer-v23', max_episode_steps=120)
class RM75OpenUpperDrawerV23Env(RM75OpenUpperDrawerV21Env):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'

    def __init__(self, *args, contact_penalty_raw=24., wrist_posture_penalty=0.,
                 wrist_posture_bonus=0., **kwargs):
        if float(wrist_posture_penalty) != 0. or float(wrist_posture_bonus) != 0.:
            raise ValueError('V23 disables BOTH posture reward and posture penalty')
        super().__init__(*args, contact_penalty_raw=contact_penalty_raw,
            wrist_posture_penalty=0., wrist_posture_bonus=0., **kwargs)

    def compute_dense_reward(self, obs, action, info):
        # Evaluate the original task objective ONCE. Do not enter any of the
        # intermediate posture reward/cost/refund layers, even with zero weights.
        # Grasp events, best progress and the original success override stay native.
        native = V1.compute_dense_reward(self, obs, action, info)
        cost = self.contact_penalty_raw * info['forbidden_contact'].float()
        reward = native - cost
        zero = torch.zeros_like(native)
        arm_cost = cost * info['arm_contact_this_step'].float()
        info.update(reward_v1_raw=native, forbidden_contact_penalty_raw=cost,
            reward_collision_penalty=-cost, reward_all_drawer_collision=-cost,
            reward_arm_collision=-arm_cost, reward_extra_collision=arm_cost-cost,
            extra_contact_penalty_raw=cost-arm_cost,
            wrist_posture_penalty_raw=zero.clone(), wrist_posture_bonus_raw=zero.clone(),
            reward_wrist_positive=zero.clone(), reward_wrist_negative=zero.clone(),
            reward_wrist_posture=zero.clone(), reward_v23_final_raw=reward.clone())
        return reward
