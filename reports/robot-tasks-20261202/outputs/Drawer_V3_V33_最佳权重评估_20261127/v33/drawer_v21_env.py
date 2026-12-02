"""V20 full episodes, stronger collision cost and explicit outward-pose reward."""
from pathlib import Path
import math
from mani_skill.utils.registration import register_env
from drawer_v20_env import RM75OpenUpperDrawerV20Env
from posture_reward import posture_reward_terms


@register_env('RM75OpenUpperDrawer-v21', max_episode_steps=120)
class RM75OpenUpperDrawerV21Env(RM75OpenUpperDrawerV20Env):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'

    def __init__(self, *args, contact_penalty_raw=24., wrist_posture_penalty=6.,
                 wrist_posture_bonus=2., wrist_outward_min_angle_deg=10.,
                 wrist_posture_full_distance=.06, wrist_posture_fade_distance=.15, **kwargs):
        if not math.isfinite(float(wrist_posture_bonus)) or wrist_posture_bonus < 0:
            raise ValueError('wrist_posture_bonus must be finite and nonnegative')
        self.wrist_posture_bonus = float(wrist_posture_bonus)
        super().__init__(*args, contact_penalty_raw=contact_penalty_raw,
            wrist_posture_penalty=wrist_posture_penalty,
            wrist_outward_min_angle_deg=wrist_outward_min_angle_deg,
            wrist_posture_full_distance=wrist_posture_full_distance,
            wrist_posture_fade_distance=wrist_posture_fade_distance, **kwargs)

    def evaluate(self):
        info = super().evaluate()
        terms = posture_reward_terms(self._pad_mid(), self.wrist_posture_link.pose.p,
            self.handle_link.pose.to_transformation_matrix()[..., :3, 1],
            info['pad_mid_to_handle_dist'], info['forbidden_contact'],
            self.wrist_outward_min_angle_deg, self.wrist_posture_full_distance,
            self.wrist_posture_fade_distance, self.wrist_posture_penalty,
            self.wrist_posture_bonus)
        fresh = (self.elapsed_steps.reshape(-1) > 0).float()
        for key in ('wrist_posture_active','wrist_posture_penalty_raw','wrist_posture_bonus_raw'):
            terms[key] *= fresh
        info.update(terms)
        # Diagnostic only, never a grasp/reward/success gate.
        info['outward_clean_success_once'] = info['wrist_outward_success_once'] & ~info['forbidden_contact_once']
        return info

    def compute_dense_reward(self, obs, action, info):
        # V20 subtracts the current posture cost exactly once via V18, after
        # the native success override, then subtracts this version's 24 cost.
        reward = super().compute_dense_reward(obs, action, info)
        bonus = info['wrist_posture_bonus_raw']
        reward = reward + bonus
        info['reward_wrist_positive'] = bonus
        info['reward_wrist_negative'] = -info['wrist_posture_penalty_raw']
        info['reward_wrist_posture'] = bonus - info['wrist_posture_penalty_raw']
        info['reward_v21_final_raw'] = reward.clone()
        return reward
