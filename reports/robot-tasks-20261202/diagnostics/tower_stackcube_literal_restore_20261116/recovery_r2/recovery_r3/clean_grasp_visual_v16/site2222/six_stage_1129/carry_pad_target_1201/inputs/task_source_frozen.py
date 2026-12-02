from __future__ import annotations

from dataclasses import asdict, dataclass
import pickle
from typing import Any, Dict, List, Optional, Sequence, Union

import dacite
import numpy as np
import sapien
import torch
from sapien.render import RenderBodyComponent
from transforms3d.euler import euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.agents.robots.realman import RM75Robot
from mani_skill.envs.tasks.digital_twins.base_env import BaseDigitalTwinEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.logging_utils import logger
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.articulation import Articulation
from mani_skill.utils.structs.link import Link
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig


TABLE_WORLD_POS = np.array([-0.12 + 0.737, 0.1, -0.9196429], dtype=np.float32)
TABLE_WORLD_QUAT = np.array(euler2quat(0, 0, np.pi / 2), dtype=np.float32)
DEFAULT_REST_QPOS = np.array(
    [
        np.pi / 2,
        0.0,
        0.0,
        -np.pi / 2,
        0.0,
        -np.pi / 2,
        np.pi / 3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)
TARGET_CUBE_BASE_POS = np.array([0.25, 0.05], dtype=np.float32)
GRIPPER_LINK_NAMES = (
    "gripper_Left_1_Link",
    "gripper_Left_Support_Link",
    "gripper_Left_2_Link",
    "gripper_Right_1_Link",
    "gripper_Right_Support_Link",
    "gripper_Right_2_Link",
)
RED_CUBE_BASE_COLOR = np.array([0.80, 0.18, 0.18], dtype=np.float32)
BLUE_CUBE_BASE_COLOR = np.array([0.20, 0.38, 0.82], dtype=np.float32)
IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
# Keep the real target geometry requested for the new experiment while using
# the historical task dynamics and reward path below unchanged.
TARGET_CUBOID_HALF_SIZE = np.array([0.025, 0.025, 0.025], dtype=np.float32)
TARGET_CUBOID_UPRIGHT_Z_THRESHOLD = float(np.cos(np.deg2rad(30.0)))
TARGET_CUBOID_DARK_GREEN = np.array([0.05, 0.32, 0.04], dtype=np.float32)
TARGET_CUBOID_LIGHT_GREEN = np.array([0.62, 0.95, 0.42], dtype=np.float32)
TARGET_CUBOID_DARK_WOOD = np.array([0.34, 0.19, 0.07], dtype=np.float32)
TARGET_CUBOID_LIGHT_WOOD = np.array([0.84, 0.68, 0.42], dtype=np.float32)
TARGET_CUBOID_CANONICAL_WOOD = np.array([0.72, 0.52, 0.29], dtype=np.float32)
SMALL_OBJECT_SPAWN_BOX_POS = np.array([0.25, 0.05], dtype=np.float32)
SMALL_OBJECT_SPAWN_BOX_HALF_SIZE = 0.1
STACK_CUBE_SPAWN_BOX_POS = np.array([0.25, 0.05], dtype=np.float32)
STACK_CUBE_SPAWN_BOX_HALF_SIZE = 0.1


def _rng_scalar(value: Any, *, cast=float):
    if torch.is_tensor(value):
        value = value.detach().cpu().reshape(-1)[0].item()
    elif isinstance(value, np.ndarray):
        value = np.asarray(value).reshape(-1)[0].item()
    return cast(value)


@dataclass
class RM75StackCubeDomainRandomizationConfig:
    initial_qpos_noise_scale: float = 0.02
    robot_color: Optional[Union[str, Sequence[float]]] = None
    randomize_lighting: bool = True
    use_background_randomlization: bool = True
    robot_roughness_range: Sequence[float] = (0.0, 0.8)
    robot_metallic_range: Sequence[float] = (0.0, 0.8)
    robot_specular_range: Sequence[float] = (0.0, 0.8)
    max_camera_offset: Sequence[float] = (0.025, 0.025, 0.025)
    camera_target_noise: float = 1e-3
    camera_view_rot_noise: float = 5e-3
    camera_fov_noise: float = np.deg2rad(2)
    lighting_groups: int = 8
    cube_half_size_range: Sequence[float] = (0.02 / 2, 0.04 / 2)
    target_cube_position_noise_xy: Sequence[float] = (0.015, 0.015)
    cube_color_jitter: float = 0.08
    cube_a_color_range: Sequence[Sequence[float]] = ((0.72, 0.05, 0.05), (0.95, 0.28, 0.22))
    cube_b_color_range: Sequence[Sequence[float]] = ((0.05, 0.18, 0.68), (0.24, 0.45, 0.95))
    # The real target is unfinished wood, so make wood tones the dominant
    # domain while retaining the historical green target and broader colors.
    target_wood_color_probability: float = 0.60
    target_green_color_probability: float = 0.20

    def dict(self):
        return {k: v for k, v in asdict(self).items()}


@register_env("RM75StackCube-v1", max_episode_steps=100)
class RM75StackCubeEnv(BaseDigitalTwinEnv):
    SUPPORTED_ROBOTS = ["RM75"]
    SUPPORTED_OBS_MODES = ["none", "state", "state_dict", "rgb+segmentation"]
    agent: RM75Robot

    def __init__(
        self,
        *args,
        robot_uids="RM75",
        control_mode="pd_joint_target_delta_pos",
        greenscreen_overlay_path=None,
        greenscreen_overlay_path_2=None,
        background_images_dir=None,
        domain_randomization_config: Union[
            RM75StackCubeDomainRandomizationConfig, dict
        ] = RM75StackCubeDomainRandomizationConfig(),
        domain_randomization: bool = True,
        base_camera_settings=dict(
            fov=np.pi / 2,
            pos=[0.3, 0.0, 0.6],
            target=[-0.1, 0.0, 0.1],
        ),
        base_camera_2_settings=dict(
            fov=52 * np.pi / 180,
            pos=[0.5, 0.3, 0.35],
            target=[0.3, 0.0, 0.1],
        ),
        spawn_box_pos=[0.25, 0.05],
        spawn_box_half_size=0.1,
        num_envs=1,
        reconfiguration_freq=None,
        table_texture_dir: str = "",
        reset_state_path_anywhere: str = "",
        reset_state_path_near_grasp: str = "",
        reset_state_path_grasped: str = "",
        reset_state_path_near_goal: str = "",
        reset_state_ratio: float = 0.0,
        reset_state_seed: int = 0,
        **kwargs,
    ):
        robot_init_qpos_noise = float(kwargs.pop("robot_init_qpos_noise", 0.02))
        if reconfiguration_freq is None:
            reconfiguration_freq = 1 if num_envs == 1 else 0
        else:
            reconfiguration_freq = int(reconfiguration_freq)

        self.use_table_texture_randomization = bool(table_texture_dir)
        self.table_texture_dir = table_texture_dir if table_texture_dir else ""
        self.domain_randomization = bool(domain_randomization)
        self.background_images_dir = background_images_dir if background_images_dir else None
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.spawn_box_pos = STACK_CUBE_SPAWN_BOX_POS.tolist()
        self.spawn_box_half_size = float(STACK_CUBE_SPAWN_BOX_HALF_SIZE)
        self.reset_state_path_anywhere = reset_state_path_anywhere
        self.reset_state_path_near_grasp = reset_state_path_near_grasp
        self.reset_state_path_grasped = reset_state_path_grasped
        self.reset_state_path_near_goal = reset_state_path_near_goal
        self.reset_state_ratio = float(reset_state_ratio)
        self.reset_state_seed = int(reset_state_seed)
        self._saved_state_pools: Dict[str, dict] = {}
        self._saved_state_categories: List[str] = []
        self._saved_actor_keys = ()
        self._saved_articulation_keys = ()
        self._reset_state_generator = None
        self._roi_registry: Dict[str, list[Union[Actor, Link]]] = {}
        self._segmentation_ids_by_roi: Dict[str, torch.Tensor] = {}

        self.domain_randomization_config = RM75StackCubeDomainRandomizationConfig()
        merged_cfg = self.domain_randomization_config.dict()
        if isinstance(
            domain_randomization_config, RM75StackCubeDomainRandomizationConfig
        ):
            self.domain_randomization_config = domain_randomization_config
        elif isinstance(domain_randomization_config, dict):
            common.dict_merge(merged_cfg, domain_randomization_config)
            self.domain_randomization_config = dacite.from_dict(
                data_class=RM75StackCubeDomainRandomizationConfig,
                data=merged_cfg,
                config=dacite.Config(strict=True),
            )

        self.use_background_randomlization = (
            self.domain_randomization_config.use_background_randomlization
        )
        self.base_camera_settings = dict(
            fov=np.pi / 2,
            pos=[0.3, 0.0, 0.6],
            target=[-0.1, 0.0, 0.1],
        )
        self.base_camera_2_settings = dict(
            fov=52 * np.pi / 180,
            pos=[0.5, 0.3, 0.35],
            target=[0.3, 0.0, 0.1],
        )
        self.base_camera_settings.update(base_camera_settings)
        self.base_camera_2_settings.update(base_camera_2_settings)

        if greenscreen_overlay_path is None:
            logger.warning("No valid greenscreen overlay path provided, no greenscreen will be used")
            self.rgb_overlay_mode = "none"
        else:
            self.rgb_overlay_paths = {
                "base_camera": greenscreen_overlay_path,
            }

        super().__init__(
            *args,
            robot_uids=robot_uids,
            control_mode=control_mode,
            num_envs=num_envs,
            reconfiguration_freq=reconfiguration_freq,
            **kwargs,
        )
        self._reset_state_generator = torch.Generator(device=self.device)
        self._reset_state_generator.manual_seed(self.reset_state_seed)
        self._reset_state_sample_generator = torch.Generator(device=self.device)
        self._reset_state_sample_generator.manual_seed(self.reset_state_seed + 1)
        device_type = (
            self.device.type
            if isinstance(self.device, torch.device)
            else str(self.device).split(":")[0]
        )
        self._use_reset_prefetch = device_type == "cuda"
        self._reset_prefetch_stream = (
            torch.cuda.Stream(device=self.device) if self._use_reset_prefetch else None
        )
        self._prefetched_reset_batch = None
        self._prefetched_reset_categories: List[str] = []
        self._prefetched_reset_k = None
        self._load_saved_reset_pools()

    @property
    def _default_sim_config(self):
        return SimConfig(
            sim_freq=100,
            control_freq=20,
            gpu_memory_config=GPUMemoryConfig(
                max_rigid_contact_count=2 ** 23, max_rigid_patch_count=2 ** 22
            ),
        )

    @property
    def _default_sensor_configs(self):
        fov_noise = 0.0
        if self.domain_randomization:
            fov_noise = _rng_scalar(
                self._batched_episode_rng.uniform(
                    -self.domain_randomization_config.camera_fov_noise,
                    self.domain_randomization_config.camera_fov_noise,
                )
            )
        return [
            CameraConfig(
                "base_camera",
                pose=sapien.Pose(),
                width=128,
                height=128,
                fov=self.base_camera_settings["fov"] + fov_noise,
                near=0.01,
                far=100,
                mount=self.camera_mount,
            ),
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(
            [0.7035496563941342, -0.3293347125034253, 0.483487136398154],
            [-0.62, 0.415, -0.205],
        )
        return CameraConfig("render_camera", pose, 512, 512, 0.7557, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(
            options,
            sapien.Pose(p=[0, 0, 0], q=euler2quat(0, 0, np.pi / 2 + np.deg2rad(30))),
            build_separate=bool(
                self.domain_randomization
                and self.domain_randomization_config.robot_color == "random"
            ),
        )

    def _split_scene_idxs(self, n_groups: int = 16):
        n_groups = max(1, int(n_groups))
        idxs = np.arange(self.num_envs, dtype=np.int32)
        groups = np.array_split(idxs, n_groups)
        return [g.tolist() for g in groups if len(g) > 0]

    def _sample_robot_material_values(self, value_range: Sequence[float]) -> np.ndarray:
        values = np.asarray(
            self._batched_main_rng.uniform(
                low=value_range[0],
                high=value_range[1],
            ),
            dtype=np.float32,
        ).reshape(-1)
        if values.shape[0] < self.num_envs:
            repeats = int(np.ceil(self.num_envs / values.shape[0]))
            values = np.tile(values, repeats)
        return values[: self.num_envs]

    def _apply_robot_visual_randomization(self) -> None:
        b = self.num_envs
        if self.domain_randomization:
            robot_roughness_vals = self._sample_robot_material_values(
                self.domain_randomization_config.robot_roughness_range
            )
            robot_metallic_vals = self._sample_robot_material_values(
                self.domain_randomization_config.robot_metallic_range
            )
            robot_specular_vals = self._sample_robot_material_values(
                self.domain_randomization_config.robot_specular_range
            )
        else:
            robot_roughness_vals = np.ones(b)
            robot_metallic_vals = np.ones(b)
            robot_specular_vals = np.ones(b)

        gripper_color = [0.02, 0.02, 0.02, 1.0]
        robot_color = self.domain_randomization_config.robot_color

        for link in self.agent.robot.links:
            link_name = link.name.split("-")[0] if "-" in link.name else link.name
            for i, obj in enumerate(getattr(link, "_objs", [])):
                render_body_component: RenderBodyComponent = obj.entity.find_component_by_type(
                    RenderBodyComponent
                )
                if render_body_component is None:
                    continue
                env_i = min(i, b - 1)
                for render_shape in render_body_component.render_shapes:
                    for part in render_shape.parts:
                        if robot_color is not None:
                            if self.domain_randomization and robot_color == "random":
                                color = (
                                    self._batched_episode_rng[env_i]
                                    .uniform(low=0.0, high=1.0, size=(3,))
                                    .tolist()
                                    + [1.0]
                                )
                                part.material.set_base_color(color)
                            else:
                                part.material.set_base_color(list(robot_color) + [1.0])
                        elif link_name in GRIPPER_LINK_NAMES:
                            part.material.set_base_color(gripper_color)
                        part.material.roughness = float(robot_roughness_vals[env_i])
                        part.material.specular = float(robot_specular_vals[env_i])
                        part.material.metallic = float(robot_metallic_vals[env_i])

    def _sample_one_light(self):
        ambient_intensity = self._batched_episode_rng.uniform(0.1, 0.5)
        if isinstance(ambient_intensity, np.ndarray):
            ambient_intensity = float(
                ambient_intensity.item() if ambient_intensity.size == 1 else ambient_intensity.flat[0])
        ambient_rgb = [ambient_intensity, ambient_intensity, ambient_intensity]

        azimuth = self._batched_episode_rng.uniform(0, 2 * np.pi)
        if isinstance(azimuth, np.ndarray):
            azimuth = float(azimuth.item() if azimuth.size == 1 else azimuth.flat[0])

        min_elevation = np.deg2rad(30)
        max_elevation = np.deg2rad(90)

        cos_min = np.cos(max_elevation)
        cos_max = np.cos(min_elevation)
        cos_elevation = self._batched_episode_rng.uniform(cos_min, cos_max)
        if isinstance(cos_elevation, np.ndarray):
            cos_elevation = float(cos_elevation.item() if cos_elevation.size == 1 else cos_elevation.flat[0])

        elevation = float(np.arccos(cos_elevation))

        sin_elevation = float(np.sin(elevation))
        cos_azimuth = float(np.cos(azimuth))
        sin_azimuth = float(np.sin(azimuth))
        cos_elevation = float(np.cos(elevation))

        light_direction = [
            sin_elevation * cos_azimuth,
            sin_elevation * sin_azimuth,
            -cos_elevation,
        ]

        shadow_scale = self._batched_episode_rng.uniform(0.1, 2.0)
        if isinstance(shadow_scale, np.ndarray):
            shadow_scale = float(shadow_scale.item() if shadow_scale.size == 1 else shadow_scale.flat[0])

        shadow_map_size = self._batched_episode_rng.choice([128])
        if isinstance(shadow_map_size, np.ndarray):
            shadow_map_size = int(shadow_map_size.item() if shadow_map_size.size == 1 else shadow_map_size.flat[0])
        else:
            shadow_map_size = int(shadow_map_size)

        light_intensity = self._batched_episode_rng.uniform(1.0, 4.0)
        if isinstance(light_intensity, np.ndarray):
            light_intensity = float(light_intensity.item() if light_intensity.size == 1 else light_intensity.flat[0])
        light_color = [light_intensity, light_intensity, light_intensity]

        return ambient_rgb, light_direction, shadow_scale, shadow_map_size, light_color

    def _load_lighting(self, options: dict):
        n_groups = 16 if self.num_envs <= 16 else 256

        if self.domain_randomization is False:
            self.scene.set_ambient_light([0.3, 0.3, 0.3])
            self.scene.add_directional_light(
                [1, 1, -1],
                [1, 1, 1],
                shadow=True,
                shadow_scale=5.0,
                shadow_map_size=128,
            )
            return

        groups = self._split_scene_idxs(n_groups=n_groups)

        for scene_idxs in groups:
            ambient_rgb, light_direction, shadow_scale, shadow_map_size, light_color = self._sample_one_light()

            for i in scene_idxs:
                self.scene.sub_scenes[i].render_system.ambient_light = ambient_rgb

            self.scene.add_directional_light(
                light_direction,
                light_color,
                shadow=True,
                shadow_scale=shadow_scale,
                shadow_map_size=shadow_map_size,
                scene_idxs=scene_idxs,
            )

    def sample_camera_poses(self, n: int, settings: Optional[Dict[str, Any]] = None):
        settings = self.base_camera_settings if settings is None else settings
        if self.domain_randomization:
            settings["pos"] = common.to_tensor(settings["pos"], device=self.device)
            settings["target"] = common.to_tensor(settings["target"], device=self.device)
            max_camera_offset = common.to_tensor(
                self.domain_randomization_config.max_camera_offset,
                device=self.device,
            )
            eyes = randomization.camera.make_camera_rectangular_prism(
                n,
                scale=max_camera_offset,
                center=settings["pos"],
                theta=0,
                device=self.device,
            )
            return randomization.camera.noised_look_at(
                eyes,
                target=settings["target"],
                look_at_noise=0.0,
                view_axis_rot_noise=0.0,
                device=self.device,
            )
        return sapien_utils.look_at(
            eye=settings["pos"],
            target=settings["target"],
            device=self.device,
        )

    def register_roi(self, name: str, obj: Union[Articulation, Actor, Link]):
        links = []
        if isinstance(obj, Articulation):
            links = list(obj.get_links())
        elif isinstance(obj, (Actor, Link)):
            links = [obj]
        self._roi_registry[name] = [link for link in links if link is not None]

    def register_roi_links(self, name: str, links: list[Union[Actor, Link]]):
        self._roi_registry[name] = [link for link in links if link is not None]

    def _mask_to_bbox(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        batch_size, height, width = mask.shape
        device = mask.device
        mask = mask > 0
        yy = (
            torch.arange(height, device=device, dtype=torch.float32)
            .view(1, height, 1)
            .expand(batch_size, height, width)
        )
        xx = (
            torch.arange(width, device=device, dtype=torch.float32)
            .view(1, 1, width)
            .expand(batch_size, height, width)
        )
        inf_val = float(height + width + 1)
        y_min = torch.where(mask, yy, inf_val).amin(dim=(-2, -1)).long().clamp(max=height)
        y_max = torch.where(mask, yy, -1.0).amax(dim=(-2, -1)).long().clamp(min=0) + 1
        x_min = torch.where(mask, xx, inf_val).amin(dim=(-2, -1)).long().clamp(max=width)
        x_max = torch.where(mask, xx, -1.0).amax(dim=(-2, -1)).long().clamp(min=0) + 1
        empty = mask.sum(dim=(-2, -1)) == 0
        out = torch.stack([y_min, x_min, y_max, x_max], dim=1)
        out[empty] = 0
        return out

    def _after_reconfigure(self, options: dict):
        super()._after_reconfigure(options)
        if self.rgb_overlay_mode != "none":
            self._segmentation_ids_by_roi = {}
            for roi_name, links in self._roi_registry.items():
                ids_list = [link.per_scene_id for link in links if link is not None]
                if ids_list:
                    self._segmentation_ids_by_roi[roi_name] = torch.unique(
                        torch.concatenate(ids_list)
                    )
        self._objects_to_remove_from_greenscreen_no_table = []

    def _get_obs_sensor_data(self, apply_texture_transforms: bool = True):
        obs = super()._get_obs_sensor_data(apply_texture_transforms)
        if self.rgb_overlay_mode == "none":
            return obs
        if self._segmentation_ids_by_roi:
            for camera_name, cam_data in obs.items():
                if "segmentation" not in cam_data:
                    continue
                actor_seg = cam_data["segmentation"][..., 0]
                height, width = actor_seg.shape[-2], actor_seg.shape[-1]
                roi_bboxes = {}
                pad = 3
                for roi_name, ids in self._segmentation_ids_by_roi.items():
                    if ids.device != actor_seg.device:
                        ids = ids.to(actor_seg.device)
                    roi_mask = torch.isin(actor_seg, ids).float()
                    bbox = self._mask_to_bbox(roi_mask)
                    bbox = bbox.clamp(min=0)
                    bbox[:, 0] = (bbox[:, 0] - pad).clamp(min=0)
                    bbox[:, 1] = (bbox[:, 1] - pad).clamp(min=0)
                    bbox[:, 2] = (bbox[:, 2] + pad).clamp(max=height)
                    bbox[:, 3] = (bbox[:, 3] + pad).clamp(max=width)
                    roi_bboxes[roi_name] = bbox
                cam_data["roi_bboxes"] = roi_bboxes
        return obs

    def _append_visual_info(self, obs: Dict, info: Dict) -> Dict:
        sensor_data = obs.get("sensor_data", {})
        for rgb_index, (_, cam_data) in enumerate(sensor_data.items()):
            if "org_rgb" in cam_data:
                info[f"org_rgb_{rgb_index}"] = cam_data["org_rgb"]
            if "mask" in cam_data:
                info[f"mask_{rgb_index}"] = cam_data["mask"]
            roi_bboxes = cam_data.get("roi_bboxes")
            if roi_bboxes is not None:
                for roi_name, bbox in roi_bboxes.items():
                    info[f"roi_bbox_{rgb_index}_{roi_name}"] = bbox
        return info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info = self._append_visual_info(obs, info)
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        info = self._append_visual_info(obs, info)
        return obs, info

    def _sample_tone_colors(
        self,
        base_color: np.ndarray,
        color_range: Sequence[Sequence[float]],
    ) -> np.ndarray:
        colors = np.repeat(base_color.reshape(1, 3), self.num_envs, axis=0)
        if self.domain_randomization:
            colors = np.asarray(
                self._batched_episode_rng.uniform(
                    low=np.asarray(color_range[0], dtype=np.float32),
                    high=np.asarray(color_range[1], dtype=np.float32),
                ),
                dtype=np.float32,
            )
            if colors.ndim == 1:
                colors = np.repeat(colors.reshape(1, 3), self.num_envs, axis=0)
            elif colors.ndim > 2:
                colors = colors.reshape(-1, colors.shape[-1])
            if colors.shape[0] < self.num_envs:
                repeats = int(np.ceil(self.num_envs / colors.shape[0]))
                colors = np.tile(colors, (repeats, 1))
            colors = colors[: self.num_envs, :3]
        colors = np.clip(colors, 0.0, 1.0)
        alpha = np.ones((self.num_envs, 1), dtype=np.float32)
        return np.concatenate([colors.astype(np.float32), alpha], axis=-1)

    def _sample_random_colors(self) -> np.ndarray:
        colors = np.asarray(
            self._batched_episode_rng.uniform(
                low=np.zeros(3, dtype=np.float32),
                high=np.ones(3, dtype=np.float32),
            ),
            dtype=np.float32,
        )
        if colors.ndim == 1:
            colors = np.repeat(colors.reshape(1, 3), self.num_envs, axis=0)
        elif colors.ndim > 2:
            colors = colors.reshape(-1, colors.shape[-1])
        if colors.shape[0] < self.num_envs:
            repeats = int(np.ceil(self.num_envs / colors.shape[0]))
            colors = np.tile(colors, (repeats, 1))
        colors = np.clip(colors[: self.num_envs, :3], 0.0, 1.0)
        alpha = np.ones((self.num_envs, 1), dtype=np.float32)
        return np.concatenate([colors.astype(np.float32), alpha], axis=-1)

    def _sample_target_cuboid_colors(self) -> np.ndarray:
        if not self.domain_randomization:
            colors = np.repeat(
                TARGET_CUBOID_CANONICAL_WOOD.reshape(1, 3),
                self.num_envs,
                axis=0,
            )
            alpha = np.ones((self.num_envs, 1), dtype=np.float32)
            return np.concatenate([colors, alpha], axis=-1)

        mode = np.asarray(
            self._batched_episode_rng.uniform(low=0.0, high=1.0),
            dtype=np.float32,
        ).reshape(-1)
        shade = np.asarray(
            self._batched_episode_rng.uniform(low=0.0, high=1.0),
            dtype=np.float32,
        ).reshape(-1, 1)
        if mode.shape[0] < self.num_envs:
            repeats = int(np.ceil(self.num_envs / mode.shape[0]))
            mode = np.tile(mode, repeats)
        if shade.shape[0] < self.num_envs:
            repeats = int(np.ceil(self.num_envs / shade.shape[0]))
            shade = np.tile(shade, (repeats, 1))
        mode = mode[: self.num_envs]
        shade = shade[: self.num_envs]

        wood_colors = (
            TARGET_CUBOID_DARK_WOOD.reshape(1, 3) * (1.0 - shade)
            + TARGET_CUBOID_LIGHT_WOOD.reshape(1, 3) * shade
        )
        green_colors = (
            TARGET_CUBOID_DARK_GREEN.reshape(1, 3) * (1.0 - shade)
            + TARGET_CUBOID_LIGHT_GREEN.reshape(1, 3) * shade
        )
        colors = self._sample_random_colors()[:, :3]
        wood_threshold = float(
            self.domain_randomization_config.target_wood_color_probability
        )
        green_threshold = wood_threshold + float(
            self.domain_randomization_config.target_green_color_probability
        )
        wood_mask = mode < wood_threshold
        green_mask = (mode >= wood_threshold) & (mode < green_threshold)
        colors[wood_mask] = wood_colors[wood_mask]
        colors[green_mask] = green_colors[green_mask]
        colors = np.clip(colors, 0.0, 1.0)
        alpha = np.ones((self.num_envs, 1), dtype=np.float32)
        return np.concatenate([colors.astype(np.float32), alpha], axis=-1)

    def _sample_target_cuboid_color(self, env_i: int) -> list[float]:
        if not self.domain_randomization:
            return TARGET_CUBOID_CANONICAL_WOOD.tolist() + [1.0]

        mode = float(self._batched_episode_rng[env_i].uniform(low=0.0, high=1.0))
        shade = float(self._batched_episode_rng[env_i].uniform(low=0.0, high=1.0))
        wood_threshold = float(
            self.domain_randomization_config.target_wood_color_probability
        )
        green_threshold = wood_threshold + float(
            self.domain_randomization_config.target_green_color_probability
        )
        if mode < wood_threshold:
            color = (
                TARGET_CUBOID_DARK_WOOD * (1.0 - shade)
                + TARGET_CUBOID_LIGHT_WOOD * shade
            )
        elif mode < green_threshold:
            color = (
                TARGET_CUBOID_DARK_GREEN * (1.0 - shade)
                + TARGET_CUBOID_LIGHT_GREEN * shade
            )
        else:
            color = self._batched_episode_rng[env_i].uniform(
                low=0.0, high=1.0, size=(3,)
            )
        color = np.clip(np.asarray(color, dtype=np.float32), 0.0, 1.0)
        return color.astype(np.float32).tolist() + [1.0]

    def _apply_cube_visual_randomization(self, env_idx: torch.Tensor) -> None:
        env_ids = set(env_idx.detach().cpu().long().flatten().tolist())
        for actor in (self.cube_a, self.cube_b):
            for env_i, obj in enumerate(getattr(actor, "_objs", [])):
                if env_i not in env_ids:
                    continue
                entity = getattr(obj, "entity", obj)
                render_body_component: RenderBodyComponent = entity.find_component_by_type(
                    RenderBodyComponent
                )
                if render_body_component is None:
                    continue
                if actor is self.cube_b:
                    color = self._sample_target_cuboid_color(env_i)
                else:
                    color = (
                        self._batched_episode_rng[env_i]
                        .uniform(low=0.0, high=1.0, size=(3,))
                        .tolist()
                        + [1.0]
                    )
                for render_shape in render_body_component.render_shapes:
                    for part in render_shape.parts:
                        part.material.set_base_color(color)

    def _build_cube_actor(
        self,
        name_prefix: str,
        colors: np.ndarray,
        density: float,
        half_sizes: Optional[torch.Tensor] = None,
    ) -> Actor:
        actors = []
        if half_sizes is None:
            half_sizes = self.cube_half_sizes[:, None].repeat(1, 3)
        for env_i in range(self.num_envs):
            builder = self.scene.create_actor_builder()
            builder.initial_pose = sapien.Pose()
            builder.set_scene_idxs([env_i])
            cube_material = sapien.pysapien.physx.PhysxMaterial(
                static_friction=0.9,
                dynamic_friction=0.9,
                restitution=0.0,
            )
            half_size = [
                float(v) for v in half_sizes[env_i].detach().cpu().reshape(-1).tolist()
            ]
            builder.add_box_collision(
                half_size=half_size,
                material=cube_material,
                density=density,
            )
            builder.add_box_visual(
                half_size=half_size,
                material=sapien.render.RenderMaterial(
                    base_color=colors[env_i],
                    specular=0.25,
                    roughness=0.6,
                    metallic=0.0,
                ),
            )
            actor = builder.build(name=f"{name_prefix}-{env_i}")
            actors.append(actor)
            self.remove_from_state_dict_registry(actor)
        return Actor.merge(actors, name=name_prefix)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()
        self.table = self.table_scene.table

        if self.domain_randomization:
            half_sizes = self._batched_episode_rng.uniform(
                low=self.domain_randomization_config.cube_half_size_range[0],
                high=self.domain_randomization_config.cube_half_size_range[1],
            )
            half_sizes = np.asarray(half_sizes, dtype=np.float32).reshape(-1)
        else:
            low, high = self.domain_randomization_config.cube_half_size_range
            half_sizes = np.full((self.num_envs,), (low + high) / 2.0, dtype=np.float32)
        self.cube_half_sizes = torch.as_tensor(
            half_sizes, device=self.device, dtype=torch.float32
        )
        self.target_cuboid_half_sizes = torch.as_tensor(
            TARGET_CUBOID_HALF_SIZE, device=self.device, dtype=torch.float32
        ).reshape(1, 3).repeat(self.num_envs, 1)
        self.target_cuboid_half_height = self.target_cuboid_half_sizes[:, 2]

        cube_a_colors = self._sample_random_colors()
        cube_b_colors = self._sample_target_cuboid_colors()
        self.cube_a = self._build_cube_actor("cube_a", cube_a_colors, density=800.0)
        self.cube_b = self._build_cube_actor(
            "cube_b",
            cube_b_colors,
            # 5 cm cube at 33 g: 0.033 / (0.05 ** 3) = 264 kg/m^3.
            density=264.0,
            half_sizes=self.target_cuboid_half_sizes,
        )
        self.add_to_state_dict_registry(self.cube_a)
        self.add_to_state_dict_registry(self.cube_b)

        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose()
        self.camera_mount = builder.build_kinematic("camera_mount")

        self.remove_object_from_greenscreen(self.agent.robot)
        self.remove_object_from_greenscreen(self.table_scene.table)
        self.remove_object_from_greenscreen(self.cube_a)
        self.remove_object_from_greenscreen(self.cube_b)
        self.remove_object_from_greenscreen_table(self.agent.robot)
        self.remove_object_from_greenscreen_table(self.table_scene.table)

        gripper_links = [
            link
            for link in self.agent.robot.links
            if (link.name.split("-")[0] if "-" in link.name else link.name)
            in GRIPPER_LINK_NAMES
        ]
        self.gripper_links = gripper_links
        self.register_roi_links("gripper", gripper_links)
        self.register_roi("cube_a", self.cube_a)
        self.register_roi("cube_b", self.cube_b)
        self._apply_robot_visual_randomization()

        self.rest_qpos = torch.tensor(DEFAULT_REST_QPOS, device=self.device)

    def _before_control_step(self):
        super()._before_control_step()
        if self.domain_randomization:
            self.camera_mount.set_pose(self.sample_camera_poses(n=self.num_envs))
            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()

    def _get_obs_agent(self):
        agent_qpos = self.agent.robot.get_qpos()
        obs = dict(
            qpos=torch.cat(
                [
                    agent_qpos[:, : len(self.agent.arm_joint_names)],
                    agent_qpos[:, len(self.agent.arm_joint_names)].unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        controller_state = self.agent.controller.get_state()
        if len(controller_state) > 0:
            obs.update(controller=controller_state)
        return obs

    def _get_arm_target_qpos(self):
        controller = getattr(self.agent, "controller", None)
        if controller is not None and hasattr(controller, "qpos"):
            qpos = controller.qpos.clone()
        else:
            qpos = self.agent.robot.get_qpos().clone()
        n_arm = len(getattr(self.agent, "arm_joint_names", []))
        if n_arm == 0:
            n_arm = min(7, qpos.shape[-1])
        return qpos[..., :n_arm]

    def _load_saved_reset_pools(self):
        path_by_category = {
            "anywhere": self.reset_state_path_anywhere,
            "near_grasp": self.reset_state_path_near_grasp,
            "grasped": self.reset_state_path_grasped,
            "near_goal": self.reset_state_path_near_goal,
        }
        self._saved_state_pools = {}
        self._saved_state_categories = []
        self._saved_actor_keys = ()
        self._saved_articulation_keys = ()
        self._prefetched_reset_batch = None
        self._prefetched_reset_categories = []
        self._prefetched_reset_k = None
        for category, reset_path in path_by_category.items():
            if not reset_path:
                continue
            with open(reset_path, "rb") as f:
                payload = pickle.load(f)
            if not isinstance(payload, dict):
                continue
            samples = payload.get("samples", [])
            valid_samples = [
                sample
                for sample in samples
                if isinstance(sample, dict) and isinstance(sample.get("env_state"), dict)
            ]
            if not valid_samples:
                continue
            env_state0 = valid_samples[0]["env_state"]
            actor_keys = tuple(sorted(env_state0.get("actors", {}).keys()))
            articulation_keys = tuple(sorted(env_state0.get("articulations", {}).keys()))
            if not actor_keys and not articulation_keys:
                continue
            if not self._saved_actor_keys and not self._saved_articulation_keys:
                self._saved_actor_keys = actor_keys
                self._saved_articulation_keys = articulation_keys
            elif (
                actor_keys != self._saved_actor_keys
                or articulation_keys != self._saved_articulation_keys
            ):
                raise RuntimeError(f"Incompatible reset state keys for category {category}")
            pool = {"actors": {}, "articulations": {}, "size": len(valid_samples)}
            for key in actor_keys:
                xs = []
                for rec in valid_samples:
                    x = torch.as_tensor(rec["env_state"]["actors"][key], dtype=torch.float32)
                    if x.ndim > 1 and x.shape[0] == 1:
                        x = x.squeeze(0)
                    xs.append(x)
                stacked = torch.stack(xs, dim=0)
                if self._use_reset_prefetch:
                    stacked = stacked.pin_memory()
                pool["actors"][key] = stacked
            for key in articulation_keys:
                xs = []
                for rec in valid_samples:
                    x = torch.as_tensor(
                        rec["env_state"]["articulations"][key], dtype=torch.float32
                    )
                    if x.ndim > 1 and x.shape[0] == 1:
                        x = x.squeeze(0)
                    xs.append(x)
                stacked = torch.stack(xs, dim=0)
                if self._use_reset_prefetch:
                    stacked = stacked.pin_memory()
                pool["articulations"][key] = stacked
            self._saved_state_pools[category] = pool
            self._saved_state_categories.append(category)

    def _sample_batched_saved_env_states_cpu(self, k: int):
        if not self._saved_state_categories:
            return None, []
        num_categories = len(self._saved_state_categories)
        sampled_categories = []
        sampled_indices = []
        for _ in range(k):
            cat_idx = int(
                torch.randint(
                    num_categories,
                    (1,),
                    generator=self._reset_state_sample_generator,
                    device=self.device,
                ).item()
            )
            category = self._saved_state_categories[cat_idx]
            pool = self._saved_state_pools[category]
            sample_idx = int(
                torch.randint(
                    pool["size"],
                    (1,),
                    generator=self._reset_state_sample_generator,
                    device=self.device,
                ).item()
            )
            sampled_categories.append(category)
            sampled_indices.append(sample_idx)
        actors = {}
        for key in self._saved_actor_keys:
            actors[key] = torch.stack(
                [
                    self._saved_state_pools[category]["actors"][key][sample_idx]
                    for category, sample_idx in zip(sampled_categories, sampled_indices)
                ],
                dim=0,
            )
        articulations = {}
        for key in self._saved_articulation_keys:
            articulations[key] = torch.stack(
                [
                    self._saved_state_pools[category]["articulations"][key][sample_idx]
                    for category, sample_idx in zip(sampled_categories, sampled_indices)
                ],
                dim=0,
            )
        return {"actors": actors, "articulations": articulations}, sampled_categories

    def _move_reset_state_batch_to_device(self, batch: Dict, non_blocking: bool = False):
        return {
            "actors": {
                key: value.to(self.device, non_blocking=non_blocking)
                for key, value in batch["actors"].items()
            },
            "articulations": {
                key: value.to(self.device, non_blocking=non_blocking)
                for key, value in batch["articulations"].items()
            },
        }

    def _schedule_reset_state_prefetch(self, k: int):
        if not self._use_reset_prefetch or k <= 0 or not self._saved_state_categories:
            self._prefetched_reset_batch = None
            self._prefetched_reset_categories = []
            self._prefetched_reset_k = None
            return
        cpu_batch, sampled_categories = self._sample_batched_saved_env_states_cpu(k)
        if cpu_batch is None:
            self._prefetched_reset_batch = None
            self._prefetched_reset_categories = []
            self._prefetched_reset_k = None
            return
        with torch.cuda.stream(self._reset_prefetch_stream):
            prefetched_batch = self._move_reset_state_batch_to_device(
                cpu_batch, non_blocking=True
            )
        self._prefetched_reset_batch = prefetched_batch
        self._prefetched_reset_categories = sampled_categories
        self._prefetched_reset_k = k

    def _sample_batched_saved_env_states(self, k: int):
        if not self._saved_state_categories:
            return None, []
        if self._use_reset_prefetch:
            if self._prefetched_reset_batch is not None and self._prefetched_reset_k == k:
                torch.cuda.current_stream(device=self.device).wait_stream(
                    self._reset_prefetch_stream
                )
                batched_states = self._prefetched_reset_batch
                restored_categories = self._prefetched_reset_categories
                self._prefetched_reset_batch = None
                self._prefetched_reset_categories = []
                self._prefetched_reset_k = None
                return batched_states, restored_categories
            self._prefetched_reset_batch = None
            self._prefetched_reset_categories = []
            self._prefetched_reset_k = None
        cpu_batch, sampled_categories = self._sample_batched_saved_env_states_cpu(k)
        if cpu_batch is None:
            return None, []
        return self._move_reset_state_batch_to_device(cpu_batch), sampled_categories

    def _restore_envs_from_saved_states(self, env_idx: torch.Tensor):
        if env_idx.numel() == 0:
            return []
        restore_count = int(env_idx.numel())
        batched_states, restored_categories = self._sample_batched_saved_env_states(
            restore_count
        )
        if batched_states is None:
            return []
        self.set_state_dict(batched_states, env_idx)
        self._schedule_reset_state_prefetch(restore_count)
        return restored_categories

    def _compute_target_cube_xy(self, batch: int) -> torch.Tensor:
        target_xy = torch.tensor(
            self.spawn_box_pos, device=self.device, dtype=torch.float32
        ).repeat(batch, 1)
        target_xy += (
            torch.rand((batch, 2), device=self.device) * 2.0 - 1.0
        ) * float(self.spawn_box_half_size)
        return target_xy

    def _compute_stack_target_pos(self) -> torch.Tensor:
        target_pos = self.cube_b.pose.p.clone()
        target_pos[:, 2] = (
            self.cube_b.pose.p[:, 2]
            + self.target_cuboid_half_height
            + self.cube_half_sizes
        )
        return target_pos

    def _compute_goal_cube_toppled(self) -> torch.Tensor:
        q = self.cube_b.pose.raw_pose[:, 3:7]
        # Quaternion order is wxyz. This is the world-space z component of the
        # cuboid's local up axis.
        up_z = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
        return up_z < TARGET_CUBOID_UPRIGHT_Z_THRESHOLD

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            env_idx = env_idx.long().flatten()
            batch = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.table_scene.table.set_pose(
                Pose.create_from_pq(
                    p=TABLE_WORLD_POS.tolist(),
                    q=TABLE_WORLD_QUAT.tolist(),
                    device=self.device,
                )
            )

            restore_env_idx = env_idx[:0]
            random_env_idx = env_idx
            if self.reset_state_ratio > 0 and self._saved_state_categories:
                restore_mask = (
                    torch.rand(
                        (batch,),
                        device=self.device,
                        generator=self._reset_state_generator,
                    )
                    < self.reset_state_ratio
                )
                restore_env_idx = env_idx[restore_mask]
                random_env_idx = env_idx[~restore_mask]

            if len(random_env_idx) > 0:
                random_batch = len(random_env_idx)
                qpos_all = self.agent.robot.get_qpos().clone().to(self.device)
                qpos_all[random_env_idx] = (
                    self.rest_qpos.unsqueeze(0).expand(random_batch, -1).clone()
                )
                noise_scale = (
                    self.domain_randomization_config.initial_qpos_noise_scale
                    if self.domain_randomization
                    else self.robot_init_qpos_noise
                )
                qpos_all[random_env_idx] += (
                    torch.randn_like(qpos_all[random_env_idx]) * float(noise_scale)
                )
                self.agent.robot.set_qpos(qpos_all)

                cube_b_pose_all = self.cube_b.pose.raw_pose.clone().to(self.device)
                target_xy = self._compute_target_cube_xy(random_batch)
                cube_b_pose_all[random_env_idx, 0] = target_xy[:, 0]
                cube_b_pose_all[random_env_idx, 1] = target_xy[:, 1]
                cube_b_pose_all[random_env_idx, 2] = self.target_cuboid_half_height[
                    random_env_idx
                ]
                cube_b_pose_all[random_env_idx, 3:7] = torch.tensor(
                    IDENTITY_QUAT, device=self.device, dtype=torch.float32
                ).repeat(random_batch, 1)
                self.cube_b.set_pose(
                    Pose.create_from_pq(
                        p=cube_b_pose_all[:, :3],
                        q=cube_b_pose_all[:, 3:7],
                    )
                )

                cube_a_pose_all = self.cube_a.pose.raw_pose.clone().to(self.device)
                spawn_center = self.agent.robot.pose.p + torch.tensor(
                    [self.spawn_box_pos[0], self.spawn_box_pos[1], 0.0],
                    device=self.device,
                    dtype=torch.float32,
                )
                cube_a_xy = (
                    torch.rand((random_batch, 2), device=self.device) * 2.0 - 1.0
                ) * float(self.spawn_box_half_size)
                spawn_center_xy = spawn_center[random_env_idx, :2]
                cube_a_xy += spawn_center_xy
                min_xy_separation = torch.maximum(
                    self.cube_half_sizes[random_env_idx] * 3.0,
                    torch.full((random_batch,), 0.08, device=self.device),
                ).reshape(-1)
                too_close = (
                    torch.linalg.norm(cube_a_xy - target_xy, dim=-1)
                    < min_xy_separation
                ).reshape(-1)
                for _ in range(8):
                    if not torch.any(too_close):
                        break
                    cube_a_xy[too_close] = (
                        (torch.rand((int(too_close.sum().item()), 2), device=self.device) * 2.0 - 1.0)
                        * float(self.spawn_box_half_size)
                        + spawn_center_xy[too_close]
                    )
                    too_close = (
                        torch.linalg.norm(cube_a_xy - target_xy, dim=-1)
                        < min_xy_separation
                    ).reshape(-1)
                cube_a_pose_all[random_env_idx, 0] = cube_a_xy[:, 0]
                cube_a_pose_all[random_env_idx, 1] = cube_a_xy[:, 1]
                cube_a_pose_all[random_env_idx, 2] = self.cube_half_sizes[random_env_idx]
                cube_a_pose_all[random_env_idx, 3:7] = torch.tensor(
                    IDENTITY_QUAT, device=self.device, dtype=torch.float32
                ).repeat(random_batch, 1)
                self.cube_a.set_pose(
                    Pose.create_from_pq(
                        p=cube_a_pose_all[:, :3],
                        q=cube_a_pose_all[:, 3:7],
                    )
                )

                cube_a_linear_velocity = self.cube_a.linear_velocity.clone()
                cube_a_angular_velocity = self.cube_a.angular_velocity.clone()
                cube_b_linear_velocity = self.cube_b.linear_velocity.clone()
                cube_b_angular_velocity = self.cube_b.angular_velocity.clone()
                cube_a_linear_velocity[random_env_idx] = 0.0
                cube_a_angular_velocity[random_env_idx] = 0.0
                cube_b_linear_velocity[random_env_idx] = 0.0
                cube_b_angular_velocity[random_env_idx] = 0.0
                self.cube_a.linear_velocity = cube_a_linear_velocity
                self.cube_a.angular_velocity = cube_a_angular_velocity
                self.cube_b.linear_velocity = cube_b_linear_velocity
                self.cube_b.angular_velocity = cube_b_angular_velocity

            if len(restore_env_idx) > 0:
                self._restore_envs_from_saved_states(restore_env_idx)

            cube_b_pose_all = self.cube_b.pose.raw_pose.clone().to(self.device)
            cube_b_pose_all[env_idx, 2] = self.target_cuboid_half_height[env_idx]
            cube_b_pose_all[env_idx, 3:7] = torch.tensor(
                IDENTITY_QUAT, device=self.device, dtype=torch.float32
            ).repeat(batch, 1)
            self.cube_b.set_pose(
                Pose.create_from_pq(
                    p=cube_b_pose_all[:, :3],
                    q=cube_b_pose_all[:, 3:7],
                )
            )
            cube_b_linear_velocity = self.cube_b.linear_velocity.clone()
            cube_b_angular_velocity = self.cube_b.angular_velocity.clone()
            cube_b_linear_velocity[env_idx] = 0.0
            cube_b_angular_velocity[env_idx] = 0.0
            self.cube_b.linear_velocity = cube_b_linear_velocity
            self.cube_b.angular_velocity = cube_b_angular_velocity
            self._apply_cube_visual_randomization(env_idx)

            self.agent.robot.set_pose(
                Pose.create_from_pq(
                    p=[0, 0, 0],
                    q=euler2quat(0, 0, np.pi / 2),
                    device=self.device,
                )
            )

            camera_pose_all = self.camera_mount.pose.raw_pose.clone().to(self.device)
            camera_pose_all[env_idx] = self.sample_camera_poses(n=batch).raw_pose
            self.camera_mount.set_pose(
                Pose.create_from_pq(
                    p=camera_pose_all[:, :3],
                    q=camera_pose_all[:, 3:7],
                )
            )

            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()
                self.scene._gpu_fetch_all()

    def get_info(self) -> dict:
        info = dict(
            elapsed_steps=self.elapsed_steps
            if not self.gpu_sim_enabled
            else self._elapsed_steps.clone()
        )
        info.update(self.evaluate())
        stack_target_pos = self._compute_stack_target_pos()
        stack_target_pose = torch.cat(
            [
                stack_target_pos,
                torch.tensor(
                    IDENTITY_QUAT, device=self.device, dtype=torch.float32
                ).repeat(self.num_envs, 1),
            ],
            dim=-1,
        )
        info.update(
            obj_pose=self.cube_a.pose.raw_pose,
            cubeA_pose=self.cube_a.pose.raw_pose,
            cubeB_pose=self.cube_b.pose.raw_pose,
            top_cube_pose=self.cube_a.pose.raw_pose,
            base_cube_pose=self.cube_b.pose.raw_pose,
            tcp_pose=self.agent.tcp_pose.raw_pose,
            target_pose=stack_target_pose,
            stack_target_pose=stack_target_pose,
            tcp_to_obj_pos=self.cube_a.pose.p - self.agent.tcp_pos,
            tcp_to_cubeA_pos=self.cube_a.pose.p - self.agent.tcp_pos,
            tcp_to_cubeB_pos=self.cube_b.pose.p - self.agent.tcp_pos,
            tcp_to_top_cube_pos=self.cube_a.pose.p - self.agent.tcp_pos,
            tcp_to_base_cube_pos=self.cube_b.pose.p - self.agent.tcp_pos,
            cubeA_to_cubeB_pos=self.cube_b.pose.p - self.cube_a.pose.p,
            top_to_base_cube_pos=self.cube_b.pose.p - self.cube_a.pose.p,
        )
        return info

    def _compute_contact_mask(
        self,
        links: Sequence[Link],
        target: Union[Actor, Link],
        force_threshold: float = 1e-2,
    ) -> torch.Tensor:
        contact_mask = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.bool
        )
        for link in links:
            contact_forces = self.scene.get_pairwise_contact_forces(link, target)
            contact_mask |= (
                torch.linalg.norm(contact_forces, dim=1) >= force_threshold
            )
        return contact_mask


    def _compute_gripper_open_reward(self):
        qpos = self.agent.robot.get_qpos()
        qlimits = self.agent.robot.get_qlimits()[0].to(self.device)
    
        gripper_idx = len(self.agent.arm_joint_names)
        gripper_qpos = qpos[:, gripper_idx]
        gripper_min = qlimits[gripper_idx, 0]
        gripper_max = qlimits[gripper_idx, 1]
    
        denom = (gripper_max - gripper_min).clamp(min=1e-6)
        normalized = ((gripper_qpos - gripper_min) / denom).clamp(0.0, 1.0)
    
        # RM75 demo/action convention: gripper_open=-1.0, gripper_close=1.0.
        # So larger normalized qpos means more closed, smaller means more open.
        open_reward = 1.0 - normalized
        return open_reward.clamp(0.0, 1.0)

    def evaluate(self):
        tcp_to_cube_a_dist = torch.linalg.norm(
            self.cube_a.pose.p - self.agent.tcp_pos, dim=-1
        )
        reached_object = tcp_to_cube_a_dist < 0.05
        is_cubeA_grasped = self.agent.is_grasping(self.cube_a)

        stack_target_pos = self._compute_stack_target_pos()
        cubeA_to_target_xy_dist = torch.linalg.norm(
            stack_target_pos[:, :2] - self.cube_a.pose.p[:, :2], dim=-1
        )
        cubeA_height_error = torch.abs(stack_target_pos[:, 2] - self.cube_a.pose.p[:, 2])
        stack_xy_tolerance = torch.full_like(self.cube_half_sizes, 0.02)
        stack_height_tolerance = torch.full_like(self.cube_half_sizes, 0.01)
        cubeA_on_cubeB = (
            (cubeA_to_target_xy_dist < stack_xy_tolerance)
            & (cubeA_height_error < stack_height_tolerance)
        )

        cube_a_lin_vel = torch.linalg.norm(self.cube_a.linear_velocity, dim=-1)
        cube_a_ang_vel = torch.linalg.norm(self.cube_a.angular_velocity, dim=-1)
        cubeA_is_stable = (cube_a_lin_vel < 0.05) & (cube_a_ang_vel < 0.5)
        robot_touching_cubeA = self._compute_contact_mask(self.gripper_links, self.cube_a)
        touching_table = self._compute_contact_mask(
            self.gripper_links, self.table_scene.table
        )
        cubeA_is_lifted = self.cube_a.pose.p[:, 2] > (
            self.cube_half_sizes + 0.04
        )
        goal_cube_toppled = self._compute_goal_cube_toppled()
        release_ready = cubeA_on_cubeB & robot_touching_cubeA & (~goal_cube_toppled)
        placed_after_release = cubeA_on_cubeB & (~robot_touching_cubeA) & (~goal_cube_toppled)

        arm_target_qpos = self._get_arm_target_qpos()
        rest_arm = self.rest_qpos[: arm_target_qpos.shape[-1]]
        distance_to_rest_qpos = torch.linalg.norm(arm_target_qpos - rest_arm, dim=-1)
        robot_static = self.agent.is_static(0.2)

        success = placed_after_release & cubeA_is_stable & robot_static
        return {
            "is_grasped": is_cubeA_grasped,
            "is_cubeA_grasped": is_cubeA_grasped,
            "reached_object": reached_object,
            "is_cubeA_lifted": cubeA_is_lifted,
            "cubeA_on_cubeB": cubeA_on_cubeB,
            "cubeA_is_stable": cubeA_is_stable,
            "cubeA_to_target_xy_dist": cubeA_to_target_xy_dist,
            "cubeA_height_error": cubeA_height_error,
            "tcp_to_cubeA_dist": tcp_to_cube_a_dist,
            "robot_touching_cubeA": robot_touching_cubeA,
            "goal_cube_toppled": goal_cube_toppled,
            "release_ready": release_ready,
            "placed_after_release": placed_after_release,
            "distance_to_rest_qpos": distance_to_rest_qpos,
            "robot_static": robot_static,
            "touching_table": touching_table,
            "success": success,
        }

    def _get_obs_extra(self, info: Dict):
        arm_target_qpos = self._get_arm_target_qpos()
        rest_arm = self.rest_qpos[: arm_target_qpos.shape[-1]]
        obs = dict(dist_to_rest_qpos=arm_target_qpos - rest_arm)
        if self.obs_mode_struct.state:
            obs.update(
                is_grasped=info["is_cubeA_grasped"],
                is_cubeA_grasped=info["is_cubeA_grasped"],
                obj_pose=self.cube_a.pose.raw_pose,
                cubeA_pose=self.cube_a.pose.raw_pose,
                cubeB_pose=self.cube_b.pose.raw_pose,
                top_cube_pose=self.cube_a.pose.raw_pose,
                base_cube_pose=self.cube_b.pose.raw_pose,
                tcp_pos=self.agent.tcp_pos,
                tcp_to_obj_pos=self.cube_a.pose.p - self.agent.tcp_pos,
                tcp_to_cubeA_pos=self.cube_a.pose.p - self.agent.tcp_pos,
                tcp_to_cubeB_pos=self.cube_b.pose.p - self.agent.tcp_pos,
                tcp_to_top_cube_pos=self.cube_a.pose.p - self.agent.tcp_pos,
                tcp_to_base_cube_pos=self.cube_b.pose.p - self.agent.tcp_pos,
                cubeA_to_cubeB_pos=self.cube_b.pose.p - self.cube_a.pose.p,
                top_to_base_cube_pos=self.cube_b.pose.p - self.cube_a.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        
        
        ungrasp_reward = self._compute_gripper_open_reward()
        tcp_pose = self.agent.tcp.pose.p
        cubeA_pos = self.cube_a.pose.p
        cubeA_to_tcp_dist = torch.linalg.norm(tcp_pose - cubeA_pos, axis=1)
        reward = 2 * (1 - torch.tanh(5 * cubeA_to_tcp_dist))
 #       print("1",reward)
        cubeB_pos = self.cube_b.pose.p
        goal_xyz = torch.hstack(
            [
                cubeB_pos[:, 0:2],
                (
                    cubeB_pos[:, 2]
                    + self.target_cuboid_half_height
                    + self.cube_half_sizes
                )[:, None],
            ]
        )
        cubeA_to_goal_xy_dist = torch.linalg.norm(goal_xyz[:, :2] - cubeA_pos[:, :2], axis=1)
        goal_xyz[:, 2] = torch.where(
            cubeA_to_goal_xy_dist < 0.02,
            goal_xyz[:, 2],
            goal_xyz[:, 2] + 0.03,
        )
        cubeA_to_goal_dist = torch.linalg.norm(goal_xyz - cubeA_pos, axis=1)
        place_reward = 1 - torch.tanh(5.0 * cubeA_to_goal_dist)

        is_cubeA_grasped = info["is_cubeA_grasped"]
        
        
        reward +=  1 - ungrasp_reward
        reward[is_cubeA_grasped] = (3 + place_reward)[is_cubeA_grasped]
        
        ungrasp_reward[~info["robot_touching_cubeA"]] = 1.0
        v = torch.linalg.norm(self.cube_a.linear_velocity, axis=1)
        av = torch.linalg.norm(self.cube_a.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)

        robot_static_reward = 1 - torch.tanh(info["distance_to_rest_qpos"])

        reward[info["release_ready"]] = (
            4 + place_reward + ungrasp_reward
        )[info["release_ready"]]
        reward[info["placed_after_release"]] = (
            7 + (static_reward + robot_static_reward) / 2.0
        )[info["placed_after_release"]]

        reward[info["success"]] = 9.0
        
        reward = reward - info["touching_table"].float() * 2.0
        reward = reward - (~info["is_cubeA_lifted"]).float()
        reward = reward - info["goal_cube_toppled"].float() * 2.0

#        print("2", reward)
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0

    def build_visual_validation_cases(self) -> list[dict[str, float]]:
        return [
            {"name": "center", "target_dx": 0.0, "target_dy": 0.0, "source_dx": 0.0, "source_dy": 0.0},
            {"name": "source_left", "target_dx": 0.0, "target_dy": 0.0, "source_dx": -self.spawn_box_half_size, "source_dy": 0.0},
            {"name": "source_right", "target_dx": 0.0, "target_dy": 0.0, "source_dx": self.spawn_box_half_size, "source_dy": 0.0},
            {"name": "source_front", "target_dx": 0.0, "target_dy": self.spawn_box_half_size * 0.6, "source_dx": 0.0, "source_dy": self.spawn_box_half_size},
            {"name": "source_back", "target_dx": 0.0, "target_dy": -self.spawn_box_half_size * 0.6, "source_dx": 0.0, "source_dy": -self.spawn_box_half_size},
            {"name": "diagonal", "target_dx": self.spawn_box_half_size * 0.35, "target_dy": -self.spawn_box_half_size * 0.35, "source_dx": -self.spawn_box_half_size, "source_dy": self.spawn_box_half_size},
        ]

    def apply_visual_validation_case(self, case: dict[str, float]) -> dict[str, list[float]]:
        device = self.device
        target_xy = torch.tensor(
            TARGET_CUBE_BASE_POS, device=device, dtype=torch.float32
        ).unsqueeze(0)
        target_xy[:, 0] += float(case["target_dx"])
        target_xy[:, 1] += float(case["target_dy"])

        cube_b_pose_all = self.cube_b.pose.raw_pose.clone().to(device)
        cube_b_pose_all[0, 0] = target_xy[0, 0]
        cube_b_pose_all[0, 1] = target_xy[0, 1]
        cube_b_pose_all[0, 2] = self.target_cuboid_half_height[0]
        cube_b_pose_all[0, 3:7] = torch.tensor(
            IDENTITY_QUAT, device=device, dtype=torch.float32
        )
        self.cube_b.set_pose(Pose.create_from_pq(p=cube_b_pose_all[:, :3], q=cube_b_pose_all[:, 3:7]))

        spawn_center = self.agent.robot.pose.p + torch.tensor(
            [self.spawn_box_pos[0], self.spawn_box_pos[1], 0.0],
            device=device,
            dtype=torch.float32,
        )
        cube_a_pose_all = self.cube_a.pose.raw_pose.clone().to(device)
        cube_a_pose_all[0, 0] = spawn_center[0, 0] + float(case["source_dx"])
        cube_a_pose_all[0, 1] = spawn_center[0, 1] + float(case["source_dy"])
        cube_a_pose_all[0, 2] = self.cube_half_sizes[0]
        cube_a_pose_all[0, 3:7] = torch.tensor(
            IDENTITY_QUAT, device=device, dtype=torch.float32
        )
        self.cube_a.set_pose(Pose.create_from_pq(p=cube_a_pose_all[:, :3], q=cube_a_pose_all[:, 3:7]))

        zero_vel = torch.zeros((self.num_envs, 3), device=device, dtype=torch.float32)
        self.cube_a.linear_velocity = zero_vel
        self.cube_a.angular_velocity = zero_vel
        self.cube_b.linear_velocity = zero_vel
        self.cube_b.angular_velocity = zero_vel
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()
            self.scene._gpu_fetch_all()
        return {
            "cube_a_pos": cube_a_pose_all[0, :3].detach().cpu().tolist(),
            "cube_b_pos": cube_b_pose_all[0, :3].detach().cpu().tolist(),
        }
