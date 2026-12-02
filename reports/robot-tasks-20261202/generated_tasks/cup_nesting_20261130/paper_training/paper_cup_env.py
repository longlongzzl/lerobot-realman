"""RM75 tabletop cup nesting on the verified StackCube visual pipeline."""
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from camera_contract import EYE, FOV, TARGET
from stack_parent import (DEFAULT_REST_QPOS, GRIPPER_LINK_NAMES, RM75StackCubeEnv,
                          TABLE_WORLD_POS, TABLE_WORLD_QUAT)
from std_patch import _sample_one_light_std


ENV_ID = 'RM75CupNestingPaper-v1'
HORIZON = 300
SOURCE_XY = (0.255, 0.005)
RECEIVER_XY = (0.255, 0.105)
ASSETS = Path(__file__).resolve().parent / 'cup_assets'
GEOMETRY = json.loads((ASSETS / 'cup_geometry.json').read_text())
ROIS = ('gripper', 'small_cup', 'large_cup')
COLOR_LOW = np.array([0.12, 0.14, 0.16, 1.0])
COLOR_HIGH = np.array([0.91, 0.91, 0.91, 1.0])


@lru_cache(maxsize=8)
def background_inventory(directory):
    paths = tuple(sorted(p for p in Path(directory).rglob('*')
                         if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}))
    if len(paths) != 40670:
        raise RuntimeError(f'Expected 40670 paper backgrounds, found {len(paths)} in {directory}')
    return paths


@lru_cache(maxsize=2048)
def resized_background(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize((140, 140), Image.Resampling.LANCZOS))


@register_env(ENV_ID, max_episode_steps=HORIZON)
class CupNestingEnv(RM75StackCubeEnv):
    def __init__(self, *, background_images_dir, table_texture_dir, greenscreen_overlay_path, **kwargs):
        self.light_samples = []
        self.background_paths_last = []
        self.table_texture_last = []
        camera = dict(pos=EYE.tolist(), target=TARGET.tolist(), fov=FOV)
        settings = dict(max_camera_offset=[0.025] * 3, camera_target_noise=0., camera_view_rot_noise=0.,
                        camera_fov_noise=float(np.deg2rad(2)), randomize_lighting=True,
                        use_background_randomlization=True, robot_roughness_range=[0.3, 0.9],
                        robot_specular_range=[0., 1.], robot_metallic_range=[0., 0.8])
        super().__init__(background_images_dir=background_images_dir, table_texture_dir=table_texture_dir,
                         greenscreen_overlay_path=greenscreen_overlay_path, domain_randomization=True,
                         base_camera_settings=camera, domain_randomization_config=settings, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(sim_freq=400, control_freq=20, gpu_memory_config=GPUMemoryConfig(
            max_rigid_contact_count=2 ** 23, max_rigid_patch_count=2 ** 22))

    def _load_background_images(self):
        self._background_images = background_inventory(self.background_images_dir)

    def _sample_background_batch(self, batch_size, target_h, target_w, device):
        assert (target_h, target_w) == (140, 140)
        chosen = random.sample(self._background_images, min(10 * batch_size, len(self._background_images)))
        self.background_paths_last = [path.name for path in chosen]
        return torch.from_numpy(np.stack([resized_background(path) for path in chosen])).to(device)

    def _sample_one_light(self):
        values = _sample_one_light_std(self)
        self.light_samples.append(values)
        self.light_samples = self.light_samples[-256:]
        return values

    def _make_rotated_render_texture(self, texture_path, theta):
        self.table_texture_last.append(Path(texture_path).name)
        return super()._make_rotated_render_texture(texture_path, theta)

    def _draw(self, low, high, size=None):
        if size is None:
            return np.asarray(self._batched_episode_rng.uniform(low, high), dtype=np.float32)
        return np.asarray(self._batched_episode_rng.uniform(low, high, size=size), dtype=np.float32)

    def _build_cup(self, name, *, kinematic):
        signs = self._draw(0.90, 1.10).reshape(self.num_envs)
        frictions = self._draw(0.3, 0.9).reshape(self.num_envs)
        density_scale = self._draw(0.80, 1.20).reshape(self.num_envs)
        rough = self._draw(0.3, 0.9).reshape(self.num_envs)
        specular = self._draw(0., 1.).reshape(self.num_envs)
        colors = COLOR_LOW + self._draw(0., 1., size=(4,)) * (COLOR_HIGH - COLOR_LOW)
        spec = GEOMETRY[name]
        hulls = sorted((ASSETS / name).glob('*.obj'))
        assert len(hulls) == 33, name
        actors = []
        for i, scale in enumerate(signs.astype(float)):
            builder = self.scene.create_actor_builder()
            builder.set_scene_idxs([i])
            builder.initial_pose = sapien.Pose(p=[*RECEIVER_XY, 0] if kinematic else [*SOURCE_XY, 0])
            material = sapien.physx.PhysxMaterial(float(frictions[i]), float(frictions[i]), 0.)
            for path in hulls:
                builder.add_convex_collision_from_file(str(path), scale=[scale] * 3, material=material,
                                                       density=1030 * float(density_scale[i]))
            if not kinematic:
                builder.set_mass_and_inertia(float(spec['mass_kg'] * scale ** 3 * density_scale[i]),
                    sapien.Pose(p=np.array(spec['com_m']) * scale),
                    np.array(spec['inertia_kg_m2']) * scale ** 5 * density_scale[i])
            visual = sapien.render.RenderMaterial(base_color=colors[i], roughness=float(rough[i]),
                                                  specular=float(specular[i]), metallic=0.)
            builder.add_visual_from_file(str(ASSETS / f'{name}_visual.glb'), scale=[scale] * 3, material=visual)
            body = builder.build_kinematic(f'{name}_{i}') if kinematic else builder.build(f'{name}_{i}')
            self.remove_from_state_dict_registry(body)
            actors.append(body)
        tensor = lambda values: torch.as_tensor(values, device=self.device, dtype=torch.float32)
        self.cup_parameters[name] = {
            'scale': tensor(signs), 'friction': tensor(frictions), 'mass_multiplier': tensor(density_scale),
            'color': tensor(colors), 'roughness': tensor(rough), 'specular': tensor(specular),
        }
        return Actor.merge(actors, name=name)

    def _load_scene(self, options):
        self._roi_registry = {}
        self.cup_parameters = {}
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.table = self.table_scene.table
        self.small_cup = self._build_cup('small_cup', kinematic=False)
        self.large_cup = self._build_cup('large_cup', kinematic=True)
        self.add_to_state_dict_registry(self.small_cup)
        self.add_to_state_dict_registry(self.large_cup)
        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose()
        self.camera_mount = builder.build_kinematic('camera_mount')
        for actor in (self.agent.robot, self.table, self.small_cup, self.large_cup):
            self.remove_object_from_greenscreen(actor)
        for actor in (self.agent.robot, self.table):
            self.remove_object_from_greenscreen_table(actor)
        self.gripper_links = [link for link in self.agent.robot.links
                              if link.name.split('-')[0] in GRIPPER_LINK_NAMES]
        self.register_roi_links('gripper', self.gripper_links)
        self.register_roi('small_cup', self.small_cup)
        self.register_roi('large_cup', self.large_cup)
        self._apply_robot_visual_randomization()
        self.rest_qpos = torch.as_tensor(DEFAULT_REST_QPOS, device=self.device)
        self.last_step = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
        self.seated_count = torch.zeros_like(self.last_step)
        self.held_count = torch.zeros_like(self.last_step)

    def _initialize_episode(self, env_idx, options):
        batch = len(env_idx)
        device = self.device
        self.table.set_pose(Pose.create_from_pq(p=TABLE_WORLD_POS.tolist(), q=TABLE_WORLD_QUAT.tolist(), device=device))
        self.agent.robot.set_pose(Pose.create_from_pq(p=[0., 0., 0.], q=euler2quat(0, 0, np.pi / 2), device=device))
        qpos = self.rest_qpos.expand(batch, -1).clone()
        qpos[:, :7] += 0.02 * torch.randn((batch, 7), device=device)
        self.agent.reset(qpos)
        quat = torch.zeros((batch, 4), device=device)
        for actor, center, jitter in ((self.small_cup, SOURCE_XY, 0.008), (self.large_cup, RECEIVER_XY, 0.008)):
            xy = torch.as_tensor(center, device=device) + (2 * torch.rand((batch, 2), device=device) - 1) * jitter
            angle = torch.rand(batch, device=device) * np.pi
            quat[:, 0], quat[:, 3] = torch.cos(angle), torch.sin(angle)
            z = torch.full((batch, 1), 0.00035 if actor is self.small_cup else 0., device=device)
            actor.set_pose(Pose.create_from_pq(p=torch.cat((xy, z), dim=-1), q=quat))
        self.small_cup.set_linear_velocity(torch.zeros((batch, 3), device=device))
        self.small_cup.set_angular_velocity(torch.zeros((batch, 3), device=device))
        self.camera_mount.set_pose(self.sample_camera_poses(n=batch))
        self.last_step[env_idx] = -1
        self.seated_count[env_idx] = 0
        self.held_count[env_idx] = 0

    def _get_obs_sensor_data(self, apply_texture_transforms=True):
        obs = super()._get_obs_sensor_data(apply_texture_transforms)
        camera = obs.get('base_camera', {})
        for name, bbox in camera.get('roi_bboxes', {}).items():
            seg = camera['segmentation'][..., 0]
            visible = torch.isin(seg, self._segmentation_ids_by_roi[name]).any((1, 2))
            bbox[~visible] = 0
        return obs

    def _get_obs_extra(self, info):
        return {'dist_to_rest_qpos': self._get_arm_target_qpos() - self.rest_qpos[:7]}

    def get_info(self):
        info = BaseEnv.get_info(self)
        info.update(small_cup_pose=self.small_cup.pose.raw_pose, large_cup_pose=self.large_cup.pose.raw_pose,
                    tcp_pose=self.agent.tcp_pose.raw_pose)
        return info

    def evaluate(self):
        small, large = self.small_cup.pose.p, self.large_cup.pose.p
        small_scale = self.cup_parameters['small_cup']['scale']
        large_scale = self.cup_parameters['large_cup']['scale']
        rim_z = large[:, 2] + 0.0332 * large_scale
        floor_z = large[:, 2] + 0.0032 * large_scale
        depth = rim_z - small[:, 2]
        xy_error = torch.linalg.norm(small[:, :2] - large[:, :2], dim=-1)
        upright = self.small_cup.pose.to_transformation_matrix()[:, 2, 2]
        finger = torch.stack([torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, self.small_cup), dim=-1)
                              for link in (self.agent.finger1_link, self.agent.finger2_link)], dim=-1)
        hand = self._compute_contact_mask(self.gripper_links, self.small_cup, 0.02)
        table = self._compute_contact_mask(self.gripper_links, self.table, 0.10)
        hit_receiver = self._compute_contact_mask(self.gripper_links, self.large_cup, 0.10)
        pair = (finger.amin(-1) >= 0.05) & ~table & ~hit_receiver
        cup_contact = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.small_cup, self.large_cup), dim=-1)
        small_table = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.small_cup, self.table), dim=-1)
        still = ((torch.linalg.norm(self.small_cup.linear_velocity, dim=-1) < 0.01) &
                 (torch.linalg.norm(self.small_cup.angular_velocity, dim=-1) < 0.30))
        seated = ((depth >= 0.020) & (xy_error < 0.04 * large_scale) & (upright > 0.6) &
                  (cup_contact >= 0.025) & ~hand & (small_table < 0.02) & still & ~hit_receiver)
        elapsed = self.elapsed_steps
        advanced = elapsed != self.last_step
        self.seated_count = torch.where(advanced, torch.where(seated, self.seated_count + 1, 0), self.seated_count)
        self.held_count = torch.where(advanced, torch.where(pair, self.held_count + 1, 0), self.held_count)
        self.last_step = elapsed.clone()
        pad_midpoint = (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p) * 0.5
        grip_point = small.clone()
        grip_point[:, 2] += 0.040 * small_scale
        return {'success': self.seated_count >= 10, 'seated': seated, 'hold_steps': self.held_count.clone(),
                'depth_m': depth, 'xy_error_m': xy_error, 'height_m': small[:, 2],
                'reach_m': torch.linalg.norm(grip_point - pad_midpoint, dim=-1),
                'rim_z_m': rim_z, 'floor_z_m': floor_z, 'upright': upright, 'pair': pair,
                'lift': pair & (small[:, 2] > 0.040), 'table_contact': table,
                'receiver_contact': hit_receiver, 'cup_support_n': cup_contact}

    def compute_dense_reward(self, obs, action, info):
        pair = info['pair'].float()
        reach = 1.0 - torch.tanh(10.0 * info['reach_m'])
        lift = (info['height_m'] / (info['rim_z_m'] + 0.018)).clamp(0., 1.)
        target_xy = 1.0 - torch.tanh(12.0 * info['xy_error_m'])
        carry = (info['height_m'] / (info['rim_z_m'] + 0.010)).clamp(0., 1.)
        alignment = ((0.045 - info['xy_error_m']) / 0.024).clamp(0., 1.)
        over_rim = alignment * ((info['depth_m'] + 0.020) / 0.020).clamp(0., 1.)
        # Keep lifting credit while lowering a held cup through the wide opening.
        lift = torch.maximum(lift, over_rim)
        carry = torch.maximum(carry, over_rim)
        insertion = (info['depth_m'] / (info['rim_z_m'] - info['floor_z_m'])).clamp(0., 1.)
        upright = ((info['upright'] - 0.60) / 0.40).clamp(0., 1.)
        reward = reach + pair * (1.5 + 2.0 * lift + 3.0 * carry * target_xy + 3.5 * alignment * insertion * upright)
        reward = torch.where(info['seated'], 12.0, reward)
        reward = torch.where(info['success'], 14.0, reward)
        return reward - 2.0 * info['table_contact'] - 2.0 * info['receiver_contact']

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 14.0
