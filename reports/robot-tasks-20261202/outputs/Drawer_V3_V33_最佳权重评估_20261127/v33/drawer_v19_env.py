"""V18 geometry and safe-step reward, with forbidden-contact episode failure."""
from pathlib import Path
import torch
from mani_skill.utils.registration import register_env
from drawer_v18_env import RM75OpenUpperDrawerV18Env
from strict_contact import qualify_success


@register_env('RM75OpenUpperDrawer-v19', max_episode_steps=120)
class RM75OpenUpperDrawerV19Env(RM75OpenUpperDrawerV18Env):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'
    collision_failure_reward = -12.0  # -1 after the unchanged /12 normalization

    def _load_scene(self, options):
        super()._load_scene(options)
        # 0: arm/palm vs every drawer part; 1: fingers vs central crossbar;
        # 2: fingers vs cabinet, upper panel/body and lower drawer.
        # Finger vs either green post (including its corner) remains legal.
        self._strict_pairs = []
        for category, robot_links, targets in (
            (0, self.non_gripper_robot_links, self.drawer_collision_links),
            (1, self.gripper_links, [self.handle_link]),
            (2, self.gripper_links, self.drawer_body_links),
        ):
            for robot_link in robot_links:
                if not robot_link._objs[0].get_collision_shapes():
                    continue
                for target in targets:
                    self._strict_pairs.append((category, robot_link, target))
        assert self._strict_pairs and {p[0] for p in self._strict_pairs} == {0, 1, 2}
        self._strict_pair_categories = torch.tensor(
            [p[0] for p in self._strict_pairs], device=self.device)
        self._strict_query = None

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        for name in ('_strict_step_contacts', '_strict_episode_contacts'):
            value = getattr(self, name, None)
            if value is None or value.shape != (3, self.num_envs):
                value = torch.zeros((3, self.num_envs), device=self.device, dtype=torch.bool)
                setattr(self, name, value)
            value[:, env_idx] = False
        if not hasattr(self, '_native_open_success_once'):
            self._native_open_success_once = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._native_open_success_once[env_idx] = False

    def _before_control_step(self):
        super()._before_control_step()
        self._strict_step_contacts.zero_()

    def _read_forbidden_contact_events(self):
        """Detect any nonzero solver pair impulse, without magnitude bands.

        GPU queries return net pair impulses, not a geometric distance test.
        Batch all pairs in one query and sample every physical substep.
        """
        if self.gpu_sim_enabled:
            if self._strict_query is None:
                body_pairs = []
                for _, robot_link, target in self._strict_pairs:
                    assert len(robot_link._bodies) == len(target._bodies) == self.num_envs
                    body_pairs.extend(zip(robot_link._bodies, target._bodies))
                self._strict_query = self.scene.px.gpu_create_contact_pair_impulse_query(body_pairs)
            self.scene.px.gpu_query_contact_pair_impulses(self._strict_query)
            impulses = self._strict_query.cuda_impulses.torch().reshape(-1, self.num_envs, 3)
        else:
            impulses = torch.stack([
                self.scene.get_pairwise_contact_impulses(robot_link, target)
                for _, robot_link, target in self._strict_pairs
            ])
        # Nonfinite simulation data is also unsafe; do not silently allow it.
        contact = (impulses != 0).any(dim=-1) | ~torch.isfinite(impulses).all(dim=-1)
        return torch.stack([
            contact[self._strict_pair_categories == category].any(dim=0)
            for category in range(3)
        ])

    def _after_simulation_step(self):
        super()._after_simulation_step()
        current = self._read_forbidden_contact_events()
        self._strict_step_contacts |= current
        self._strict_episode_contacts |= current

    def evaluate(self):
        info = super().evaluate()
        native_success = info['success'].clone()
        self._native_open_success_once |= native_success
        success, success_once, failed = qualify_success(
            native_success, self._native_open_success_once, self._strict_episode_contacts)
        self.success_once.copy_(success_once)
        info.update(
            native_open_success=native_success,
            native_open_success_once=self._native_open_success_once.clone(),
            success=success, success_once=success_once, fail=failed,
            forbidden_contact=self._strict_step_contacts.any(dim=0).clone(),
            forbidden_contact_once=failed.clone(),
            arm_contact_once=self._strict_episode_contacts[0].clone(),
            crossbar_contact_once=self._strict_episode_contacts[1].clone(),
            gripper_body_contact_once=self._strict_episode_contacts[2].clone(),
            strict_arm_contact=self._strict_step_contacts[0].clone(),
            strict_crossbar_contact=self._strict_step_contacts[1].clone(),
            strict_body_contact=self._strict_step_contacts[2].clone(),
        )
        # These V18 diagnostics must not advertise a collision as success.
        info['wrist_outward_success'] &= ~failed
        self.wrist_outward_success_once &= ~failed
        info['wrist_outward_success_once'] = self.wrist_outward_success_once.clone()
        return info

    def compute_dense_reward(self, obs, action, info):
        original = super().compute_dense_reward(obs, action, info)
        reward = torch.where(info['fail'], torch.full_like(original, self.collision_failure_reward), original)
        info['reward_strict_contact_override'] = reward - original
        info['reward_strict_final_raw'] = reward.clone()
        return reward

    def step(self, action):
        obs, reward, _, truncated, info = super().step(action)
        # Keep rewarding a safely opened drawer through the original horizon;
        # only a forbidden contact ends early. This avoids making rapid success
        # less profitable than indefinitely hovering in the grasp reward zone.
        return obs, reward, info['fail'].clone(), truncated, info
