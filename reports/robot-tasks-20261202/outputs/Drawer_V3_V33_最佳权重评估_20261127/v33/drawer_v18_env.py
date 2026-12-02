"""V17 model/reward plus one near-handle, outward-wrist posture cost."""
from pathlib import Path
import math
import torch
from mani_skill.utils.registration import register_env
from drawer_v17_env import RM75OpenUpperDrawerV17Env
from wrist_posture import outward_wrist_terms


@register_env('RM75OpenUpperDrawer-v18', max_episode_steps=120)
class RM75OpenUpperDrawerV18Env(RM75OpenUpperDrawerV17Env):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'

    def __init__(self, *args, wrist_outward_min_angle_deg=10.0,
                 wrist_posture_penalty=2.0, wrist_posture_full_distance=0.06,
                 wrist_posture_fade_distance=0.12, **kwargs):
        values = (wrist_outward_min_angle_deg, wrist_posture_penalty,
                  wrist_posture_full_distance, wrist_posture_fade_distance)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError('Wrist posture settings must be finite')
        if not 0 < wrist_outward_min_angle_deg < 90 or wrist_posture_penalty < 0:
            raise ValueError('Use an outward angle in (0, 90) and nonnegative weight')
        if not 0 <= wrist_posture_full_distance < wrist_posture_fade_distance:
            raise ValueError('Require 0 <= full distance < fade distance')
        self.wrist_outward_min_angle_deg = float(wrist_outward_min_angle_deg)
        self.wrist_posture_penalty = float(wrist_posture_penalty)
        self.wrist_posture_full_distance = float(wrist_posture_full_distance)
        self.wrist_posture_fade_distance = float(wrist_posture_fade_distance)
        super().__init__(*args, **kwargs)

    def _load_scene(self, options):
        super()._load_scene(options)
        self.wrist_posture_link = self.agent.robot.links_map['gripper_base_link']
        if not self.wrist_posture_link._objs[0].get_collision_shapes():
            raise RuntimeError('Posture reference must be the physical gripper base')

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        for name in ('wrist_posture_violation_once', 'wrist_outward_grasp_once',
                     'wrist_outward_success_once'):
            if not hasattr(self, name):
                setattr(self, name, torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))
            else:
                getattr(self, name)[env_idx] = False

    def evaluate(self):
        info = super().evaluate()
        terms = outward_wrist_terms(
            self._pad_mid(), self.wrist_posture_link.pose.p,
            self.handle_link.pose.to_transformation_matrix()[..., :3, 1],
            info['pad_mid_to_handle_dist'], self.wrist_outward_min_angle_deg,
            self.wrist_posture_full_distance, self.wrist_posture_fade_distance,
            self.wrist_posture_penalty)
        fresh = self.elapsed_steps.reshape(-1) > 0
        terms['wrist_posture_active'] *= fresh.float()
        terms['wrist_posture_penalty_raw'] *= fresh.float()
        terms['wrist_outward_grasp'] = info['handle_grasped'] & terms['wrist_outward_ok'] & fresh
        terms['wrist_outward_success'] = info['success'] & terms['wrist_outward_ok'] & fresh
        violation = (terms['wrist_posture_active'] > 0) & (~terms['wrist_outward_ok']) & fresh
        # Idempotent episode diagnostics: repeated get_info/evaluate calls do
        # not double-count. They never alter native grasp or task success.
        self.wrist_posture_violation_once |= violation
        self.wrist_outward_grasp_once |= terms['wrist_outward_grasp']
        self.wrist_outward_success_once |= terms['wrist_outward_success']
        for name in ('wrist_posture_violation_once', 'wrist_outward_grasp_once',
                     'wrist_outward_success_once'):
            terms[name] = getattr(self, name).clone()
        info.update(terms)
        return info

    def compute_dense_reward(self, obs, action, info):
        reward = super().compute_dense_reward(obs, action, info)
        penalty = info['wrist_posture_penalty_raw']
        info['reward_wrist_posture'] = -penalty
        # After V1's success override AND V17's collision cost. No changes to
        # reach/close/grasp/progress/success, action, observations, or geometry.
        return reward - penalty
