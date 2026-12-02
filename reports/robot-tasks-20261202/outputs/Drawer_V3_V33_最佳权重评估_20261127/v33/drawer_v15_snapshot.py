"""V1 learning task restored: only add non-gripper/drawer collision cost."""
import torch
from pathlib import Path
from mani_skill.utils.registration import register_env
from drawer_v1_snapshot import RM75OpenUpperDrawerEnv as V1Env


@register_env('RM75OpenUpperDrawer-v15', max_episode_steps=120)
class RM75OpenUpperDrawerV15Env(V1Env):
    forbidden_contact_force_threshold = 0.05
    forbidden_contact_penalty = 2.0
    _background_pool_cache = {}

    def _load_background_images(self):
        # Reuse immutable decoded images; the set and random sampling are unchanged.
        if self.background_images_dir is None:return
        key = str(Path(self.background_images_dir).resolve())
        if key in self._background_pool_cache:
            self._background_images = self._background_pool_cache[key]
            print(f'Reusing {len(self._background_images)} decoded background images', flush=True)
            return
        super()._load_background_images()
        if self._background_images:self._background_pool_cache[key] = self._background_images

    def _load_scene(self, options):
        super()._load_scene(options)
        allowed = {link.name for link in self.gripper_links}
        assert len(allowed) == 6, allowed
        self.non_gripper_robot_links = [link for link in self.agent.robot.links if link.name not in allowed]
        self.drawer_collision_links = [self.frame_link, self.lower_drawer_link,
                                       self.upper_drawer_link, self.handle_link]
        assert all(link is not None for link in self.drawer_collision_links)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if not hasattr(self, 'arm_contact_once'):
            self.arm_contact_once = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            self.arm_contact_once[env_idx] = False

    def _forbidden_arm_drawer_contact(self):
        maximum = torch.zeros(self.num_envs, device=self.device)
        for robot_link in self.non_gripper_robot_links:
            for drawer_link in self.drawer_collision_links:
                force = self.scene.get_pairwise_contact_forces(robot_link, drawer_link)
                maximum = torch.maximum(maximum, force.norm(dim=-1))
        return maximum >= self.forbidden_contact_force_threshold, maximum

    def evaluate(self):
        info = super().evaluate()
        contact, force = self._forbidden_arm_drawer_contact()
        fresh = self.elapsed_steps.reshape(-1) > 0
        contact &= fresh
        force = torch.where(fresh, force, torch.zeros_like(force))
        self.arm_contact_once |= contact
        arm = self.agent.controller.controllers['arm']
        target = getattr(arm, '_target_qpos', None)
        target_error = torch.zeros(self.num_envs, device=self.device)
        if target is not None:
            target_error = (target - self.agent.robot.qpos[:, :len(self.agent.arm_joint_names)]).abs().amax(-1)
        info.update(forbidden_arm_drawer_contact=contact,
                    forbidden_arm_drawer_contact_force=force,
                    arm_contact_once=self.arm_contact_once.clone(),
                    arm_target_error=target_error,
                    physical_open=info['drawer_extension'] >= self.drawer_open_threshold)
        return info

    def compute_dense_reward(self, obs, action, info):
        # Do not alter the V1 reach/close/grasp/progress/success computation.
        original = super().compute_dense_reward(obs, action, info)
        penalty = self.forbidden_contact_penalty * info['forbidden_arm_drawer_contact'].float()
        info['reward_v1_raw'] = original
        info['reward_arm_collision'] = -penalty
        # Subtract AFTER V1's success override so successful contact is penalized too.
        return original - penalty
