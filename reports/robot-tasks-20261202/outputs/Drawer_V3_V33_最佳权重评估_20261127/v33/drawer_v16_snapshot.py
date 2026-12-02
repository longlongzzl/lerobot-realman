"""V15 reward with a complete U handle and union-capped forbidden contacts.

The V1 learning objective and native two-finger grasp rule are unchanged.
Splitting the handle into fixed links only makes contact regions observable.
"""
from pathlib import Path
import torch
from mani_skill.utils import common
from mani_skill.utils.registration import register_env
from drawer_v15_snapshot import RM75OpenUpperDrawerV15Env

ROOT = Path(__file__).resolve().parent


def native_grasp_from_forces(left_force, right_force, left_axis, right_axis,
                             min_force=0.25, max_angle=100):
    """Exactly RM75.is_grasping, applied to the summed whole-handle force."""
    left_ok = (left_force.norm(dim=-1) >= min_force) & (
        torch.rad2deg(common.compute_angle_between(left_axis, left_force)) <= max_angle)
    right_ok = (right_force.norm(dim=-1) >= min_force) & (
        torch.rad2deg(common.compute_angle_between(right_axis, right_force)) <= max_angle)
    return left_ok & right_ok


def collision_costs(arm_contact, crossbar_contact, body_contact,
                    arm_weight=2.0, crossbar_weight=1.0, body_weight=2.0):
    """One capped penalty per step, never a sum over links/contact points."""
    previous = arm_weight * arm_contact.float()
    total = torch.maximum(previous, torch.maximum(
        crossbar_weight * crossbar_contact.float(), body_weight * body_contact.float()))
    return previous, total, total - previous


@register_env('RM75OpenUpperDrawerV16Control-v0', max_episode_steps=120)
class RM75OpenUpperDrawerV16ControlEnv(RM75OpenUpperDrawerV15Env):
    """Isolated unchanged V15 geometry/reward for paired replay."""
    DOOR_URDF = ROOT / 'baseline_asset' / 'drawer.urdf'


@register_env('RM75OpenUpperDrawer-v16', max_episode_steps=120)
class RM75OpenUpperDrawerV16Env(RM75OpenUpperDrawerV15Env):
    DOOR_URDF = ROOT / 'drawer_asset' / 'drawer.urdf'
    crossbar_contact_penalty = 1.0
    gripper_body_contact_penalty = 2.0

    def _load_scene(self, options):
        super()._load_scene(options)
        self.left_handle_post = self.door.links_map['left_handle_post']
        self.right_handle_post = self.door.links_map['right_handle_post']
        self.handle_collision_links = [self.handle_link, self.left_handle_post, self.right_handle_post]
        self.drawer_body_links = [self.frame_link, self.lower_drawer_link, self.upper_drawer_link]
        self.drawer_collision_links = self.drawer_body_links + self.handle_collision_links

    def _is_handle_grasped(self):
        # Querying only 'handle' would discard all valid post contacts.
        forces = []
        for finger in (self.agent.finger1_link, self.agent.finger2_link):
            forces.append(torch.stack([
                self.scene.get_pairwise_contact_forces(finger, part)
                for part in self.handle_collision_links], dim=0).sum(dim=0))
        left_axis = self.agent.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        right_axis = -self.agent.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        return native_grasp_from_forces(*forces, left_axis, right_axis,
                                       min_force=self.grasp_min_force, max_angle=100)

    def _gripper_contact_max(self, targets):
        maximum = torch.zeros(self.num_envs, device=self.device)
        for finger in self.gripper_links:
            for target in targets:
                force = self.scene.get_pairwise_contact_forces(finger, target)
                maximum = torch.maximum(maximum, force.norm(dim=-1))
        return maximum

    def evaluate(self):
        info = super().evaluate()
        fresh = self.elapsed_steps.reshape(-1) > 0
        for key, targets in (
            ('gripper_crossbar', [self.handle_link]),
            ('gripper_body', self.drawer_body_links),
            ('gripper_left_post', [self.left_handle_post]),
            ('gripper_right_post', [self.right_handle_post]),
        ):
            force = self._gripper_contact_max(targets)
            force = torch.where(fresh, force, torch.zeros_like(force))
            info[key + '_contact_force'] = force
            info[key + '_contact'] = (force >= self.forbidden_contact_force_threshold) & fresh
        previous, total, extra = collision_costs(
            info['forbidden_arm_drawer_contact'], info['gripper_crossbar_contact'],
            info['gripper_body_contact'], self.forbidden_contact_penalty,
            self.crossbar_contact_penalty, self.gripper_body_contact_penalty)
        info['forbidden_contact_penalty_raw'] = total
        info['extra_contact_penalty_raw'] = extra
        # Diagnostic only: never gates success, progress or the native grasp reward.
        info['clean_post_grasp'] = (
            info['handle_grasped'] & info['gripper_left_post_contact'] &
            info['gripper_right_post_contact'] & (total == 0))
        return info

    def compute_dense_reward(self, obs, action, info):
        previous_reward = super().compute_dense_reward(obs, action, info)
        _, total, extra = collision_costs(
            info['forbidden_arm_drawer_contact'], info['gripper_crossbar_contact'],
            info['gripper_body_contact'], self.forbidden_contact_penalty,
            self.crossbar_contact_penalty, self.gripper_body_contact_penalty)
        info['reward_extra_collision'] = -extra
        info['reward_all_drawer_collision'] = -total
        # V15 already deducted the arm cost. Deduct only the union's increment,
        # after V1's success override. Do not change any positive reward/gate.
        return previous_reward - extra
