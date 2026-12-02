"""V33: compact crossbar, V3 core reach/grasp/pull rewards, collision cost."""
from pathlib import Path
import torch
from mani_skill.utils.registration import register_env
from drawer_v23_env import RM75OpenUpperDrawerV23Env
from drawer_v1_snapshot import RM75OpenUpperDrawerEnv as V1

@register_env('RM75OpenUpperDrawer-v24', max_episode_steps=120)
class RM75OpenUpperDrawerV24Env(RM75OpenUpperDrawerV23Env):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'
    handle_local_query = (0., .0275, .02485)

    def _load_scene(self, options):
        super()._load_scene(options)
        # Legal finger/crossbar contacts must never enter forbidden queries.
        self._strict_pairs = [p for p in self._strict_pairs if p[0] != 1]
        for finger in self.gripper_links:
            if finger._objs[0].get_collision_shapes():
                for target in [self.left_handle_post, self.right_handle_post, self.table_scene.table]:
                    self._strict_pairs.append((2, finger, target))
        self._strict_pair_categories = torch.tensor([p[0] for p in self._strict_pairs], device=self.device)
        self._strict_query = None

    def _is_handle_grasped(self):
        return V1._is_handle_grasped(self)

    def compute_dense_reward(self, obs, action, info):
        grasped = info['handle_grasped']
        reach = 2.0 * (1.0 - torch.tanh(12.0 * info['pad_mid_to_handle_dist']))
        if not hasattr(self, '_grasp_bonus_paid'):
            self._grasp_bonus_paid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        event = grasped & ~self._grasp_bonus_paid
        self._grasp_bonus_paid |= grasped
        previous = self.best_drawer_extension.clone()
        self.best_drawer_extension = torch.maximum(previous, torch.where(grasped, info['drawer_extension'], previous))
        progress = 120.0 * (self.best_drawer_extension - previous).clamp(0., .012)
        task = torch.where(grasped, 4.0 + 5.0 * info['drawer_open_fraction'], reach)
        task = task + 2.0 * event.float() + progress
        # V3's sustained opening objective, not V24's one-time success override.
        task = torch.where(info['success'], torch.full_like(task, 12.), task)
        cost = 2.0 * info['forbidden_contact'].float()
        reward = task - cost
        zero = torch.zeros_like(reward)
        if not hasattr(self, '_success_bonus_paid'):
            self._success_bonus_paid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        success_event = info['success'] & ~self._success_bonus_paid
        self._success_bonus_paid |= info['success']
        info.update(success_event=success_event, success_event_once=self._success_bonus_paid.clone(),
                    reward_success_event_raw=12.0 * success_event.float(),
                    reward_success_repeat_removed=zero.clone(),
                    reward_v1_repeated_raw=task.clone(),
                    wrist_posture_penalty_raw=zero.clone(), wrist_posture_bonus_raw=zero.clone(),
                    reward_wrist_positive=zero.clone(), reward_wrist_negative=zero.clone(),
                    extra_contact_penalty_raw=cost - 2.0 * info['arm_contact_this_step'].float(),
                    reward_extra_collision=2.0 * info['arm_contact_this_step'].float() - cost)
        info.update(reward_v1_raw=task, reward_v24_final_raw=reward.clone(),
                    reward_collision_penalty=-cost, reward_all_drawer_collision=-cost,
                    forbidden_contact_penalty_raw=cost, reward_wrist_posture=zero,
                    reward_reach_raw=torch.where(grasped, zero, reach),
                    reward_grasp_event_raw=2.0 * event.float(), reward_pull_progress_raw=progress,
                    reward_arm_collision=-2.0 * info['arm_contact_this_step'].float())
        return reward
