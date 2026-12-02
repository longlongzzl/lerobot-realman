"""RM75 task: grasp the black handle and pull the upper drawer open."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras.RM75_open_door import (
    RM75OpenDoorEnv,
)
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose


@dataclass
class RM75OpenUpperDrawerRandomizationConfig:
    initial_qpos_noise_scale: float = 0.02
    robot_color: Optional[Union[str, Sequence[float]]] = None
    randomize_lighting: bool = True
    max_camera_offset: Sequence[float] = (0.025, 0.025, 0.025)
    camera_target_noise: float = 1e-3
    camera_view_rot_noise: float = 5e-3
    camera_fov_noise: float = np.deg2rad(2.0)
    use_background_randomlization: bool = True

    # Existing OpenDoor uses roughly +/-2.5 cm and CoatHanger +/-2 cm.
    # The drawer deliberately uses a wider, still reachable +/-3.5 cm box.
    cabinet_spawn_center: Sequence[float] = (0.22, 0.22)
    cabinet_spawn_xy_half_size: Sequence[float] = (0.050, 0.050)
    # Cover a full 90-degree sector while staying on the camera-visible side.
    # A 128-scene audit showed self-occlusion below roughly -7 degrees, so the
    # tested range is shifted to -5..+85 degrees.
    cabinet_camera_yaw_offset: float = np.deg2rad(40.0)
    cabinet_facing_yaw_noise: Sequence[float] = (
        np.deg2rad(-45.0),
        np.deg2rad(45.0),
    )

    def dict(self):
        return {k: v for k, v in asdict(self).items()}


@register_env("RM75OpenUpperDrawer-v1", max_episode_steps=120)
class RM75OpenUpperDrawerEnv(RM75OpenDoorEnv):
    """Pull the upper drawer at least 60 mm using its handle.

    Only two visual ROIs are exposed: ``gripper`` and ``handle``.  The white
    cabinet, both white drawers, table, and robot arm are context rather than
    attention targets.
    """

    SUPPORTED_OBS_MODES = ["rgb+segmentation"]
    _ASSET_DIR = Path(__file__).resolve().parent
    DOOR_URDF = _ASSET_DIR / "drawer_asset" / "drawer.urdf"

    drawer_open_threshold = 0.060
    drawer_joint_limit = 0.080
    grasp_min_force = 0.25
    reach_distance_threshold = 0.050
    handle_local_query = (0.0, 0.022, 0.02485)

    # Original drawer arm posture for the V30 single-variable comparison. Only the seven arm joints change; preserve the original
    # six-joint gripper rest state and all reset noise.
    INITIAL_ARM_QPOS = (
        np.pi / 2,
        0.0,
        0.0,
        -np.pi / 2,
        0.0,
        -np.pi / 2,
        np.pi / 3,
    )

    def __init__(
        self,
        *args,
        domain_randomization_config: Union[
            RM75OpenUpperDrawerRandomizationConfig, dict
        ] = RM75OpenUpperDrawerRandomizationConfig(),
        domain_randomization: bool = True,
        num_envs: int = 1,
        reconfiguration_freq=None,
        **kwargs,
    ):
        if not self.DOOR_URDF.exists():
            raise FileNotFoundError(f"Missing drawer asset: {self.DOOR_URDF}")

        defaults = RM75OpenUpperDrawerRandomizationConfig().dict()
        if isinstance(domain_randomization_config, RM75OpenUpperDrawerRandomizationConfig):
            merged = domain_randomization_config.dict()
        elif isinstance(domain_randomization_config, dict):
            unknown = set(domain_randomization_config) - set(defaults)
            if unknown:
                raise ValueError(f"Unknown drawer randomization keys: {sorted(unknown)}")
            merged = defaults | domain_randomization_config
        else:
            raise TypeError("domain_randomization_config must be a dict or drawer config")
        self.drawer_randomization_config = RM75OpenUpperDrawerRandomizationConfig(**merged)

        # The parent provides the proven RM75 camera, lighting, table,
        # greenscreen and vectorized-articulation plumbing.  Only pass fields
        # understood by its strict OpenDoor config.
        parent_cfg = {
            k: merged[k]
            for k in (
                "initial_qpos_noise_scale",
                "robot_color",
                "randomize_lighting",
                "max_camera_offset",
                "camera_target_noise",
                "camera_view_rot_noise",
                "camera_fov_noise",
                "use_background_randomlization",
            )
        }
        parent_cfg.update(
            randomize_door_color=False,
            door_color_randomization_prob=0.0,
        )
        if reconfiguration_freq is None:
            reconfiguration_freq = 1 if num_envs == 1 else 0
        super().__init__(
            *args,
            domain_randomization_config=parent_cfg,
            domain_randomization=domain_randomization,
            num_envs=num_envs,
            reconfiguration_freq=reconfiguration_freq,
            **kwargs,
        )

    # The drawer has no latch or spring-loaded handle.
    def _setup_handle_spring_drive(self):
        return None

    def _update_handle_spring_drive(self):
        return None

    def _before_control_step(self):
        return None

    def _randomize_door_colors(self):
        # URDF materials intentionally remain white/black in every episode.
        return None

    def _load_scene(self, options: dict):
        # The deployed OpenDoor v38 parent indexes its fixed material arrays as
        # ``values[i][0]`` even though the non-randomized branch creates 1-D
        # arrays.  Let that parent execute its already-proven randomized array
        # path during scene construction, then restore the requested flag.
        # Episode, camera and cabinet randomization still obey the original
        # setting because they run after scene construction.
        requested_domain_randomization = self.domain_randomization
        if not requested_domain_randomization:
            self.domain_randomization = True
        try:
            super()._load_scene(options)
        finally:
            self.domain_randomization = requested_domain_randomization

        self.rest_qpos = self.rest_qpos.clone()
        n_arm = len(self.agent.arm_joint_names)
        self.rest_qpos[:n_arm] = torch.tensor(
            self.INITIAL_ARM_QPOS,
            dtype=self.rest_qpos.dtype,
            device=self.device,
        )

        self.upper_drawer_link = self.door.links_map.get("door")
        self.lower_drawer_link = self.door.links_map.get("lower_drawer")
        self.frame_link = self.door.links_map.get("frame")
        self.handle_link = self.door.links_map.get("handle")
        self.handle_query_link = self.handle_link
        self.handle_attention_link = self.handle_link

        if self.upper_drawer_link is None or self.handle_link is None:
            raise RuntimeError("drawer.urdf must provide links named 'door' and 'handle'")
        if self.door_joint is None:
            raise RuntimeError("drawer.urdf must provide the active 'door_joint'")

        gripper_names = {
            "gripper_Left_1_Link",
            "gripper_Left_Support_Link",
            "gripper_Left_2_Link",
            "gripper_Right_1_Link",
            "gripper_Right_Support_Link",
            "gripper_Right_2_Link",
        }
        self.gripper_links = [
            link
            for link in self.agent.robot.links
            if (link.name.split("-")[0] if "-" in link.name else link.name)
            in gripper_names
        ]
        # Critical invariant: exactly two ROI heads, in this deterministic order.
        self._roi_registry = {}
        self._segmentation_ids_by_roi = {}
        self.register_roi_links("gripper", self.gripper_links)
        self.register_roi("handle", self.handle_link)

    def _after_reconfigure(self, options: dict):
        super()._after_reconfigure(options)
        ids_by_roi = {}
        for roi_name, links in self._roi_registry.items():
            ids = [link.per_scene_id for link in links if link is not None]
            if ids:
                ids_by_roi[roi_name] = torch.unique(torch.concatenate(ids))
        self._segmentation_ids_by_roi = ids_by_roi

    def _get_obs_sensor_data(self, apply_texture_transforms: bool = True):
        # Parent returns the fully composited sensor data.  Recompute ROI boxes
        # unconditionally so training also works with rgb_overlay_mode='none'.
        obs = super()._get_obs_sensor_data(apply_texture_transforms)
        for camera_data in obs.values():
            segmentation = camera_data.get("segmentation")
            if segmentation is None:
                continue
            actor_seg = segmentation[..., 0]
            height, width = actor_seg.shape[-2:]
            roi_bboxes = {}
            for roi_name in ("gripper", "handle"):
                ids = self._segmentation_ids_by_roi.get(roi_name)
                if ids is None:
                    continue
                ids = ids.to(actor_seg.device)
                bbox = self._mask_to_bbox(torch.isin(actor_seg, ids))
                pad = 3
                bbox[:, 0] = (bbox[:, 0] - pad).clamp(min=0)
                bbox[:, 1] = (bbox[:, 1] - pad).clamp(min=0)
                bbox[:, 2] = (bbox[:, 2] + pad).clamp(max=height)
                bbox[:, 3] = (bbox[:, 3] + pad).clamp(max=width)
                roi_bboxes[roi_name] = bbox
            camera_data["roi_bboxes"] = roi_bboxes
        return obs

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            env_idx = env_idx.long().flatten()
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.table_scene.table.set_pose(self.table_pose)

            robot_pose = Pose.create_from_pq(
                p=[0, 0, 0], q=euler2quat(0, 0, np.pi / 2), device=self.device
            )
            self.agent.robot.set_pose(robot_pose)
            qpos = self.rest_qpos.unsqueeze(0).expand(b, -1).clone()
            if self.domain_randomization:
                qpos += torch.randn_like(qpos) * float(
                    self.drawer_randomization_config.initial_qpos_noise_scale
                )
            self.agent.robot.set_qpos(qpos)

            cfg = self.drawer_randomization_config
            center = torch.tensor(cfg.cabinet_spawn_center, device=self.device)
            half = torch.tensor(cfg.cabinet_spawn_xy_half_size, device=self.device)
            cabinet_xy = center.unsqueeze(0).expand(b, -1).clone()
            if self.domain_randomization:
                cabinet_xy += (torch.rand((b, 2), device=self.device) * 2 - 1) * half

            # Local +Y is the drawer pull direction. Aim it at the robot, then
            # perturb yaw without allowing a sideways/backwards task.
            toward_robot = torch.atan2(-cabinet_xy[:, 1], -cabinet_xy[:, 0])
            base_yaw = toward_robot - np.pi / 2
            if self.domain_randomization:
                yaw_noise = torch.empty((b,), device=self.device).uniform_(
                    float(cfg.cabinet_facing_yaw_noise[0]),
                    float(cfg.cabinet_facing_yaw_noise[1]),
                )
            else:
                yaw_noise = torch.zeros((b,), device=self.device)
            yaw = base_yaw + float(cfg.cabinet_camera_yaw_offset) + yaw_noise
            cabinet_p = torch.zeros((b, 3), device=self.device)
            cabinet_p[:, :2] = cabinet_xy
            cabinet_p[:, 2] = 0.001
            cabinet_q = torch.zeros((b, 4), device=self.device)
            cabinet_q[:, 0] = torch.cos(yaw / 2)
            cabinet_q[:, 3] = torch.sin(yaw / 2)
            self.door.set_pose(Pose.create_from_pq(p=cabinet_p, q=cabinet_q))

            drawer_qpos = torch.zeros((b, self.door.max_dof), device=self.device)
            drawer_qvel = torch.zeros_like(drawer_qpos)
            self.door.set_qpos(drawer_qpos)
            self.door.set_qvel(drawer_qvel)

            for name, dtype in (
                ("handle_grasped_once", torch.bool),
                ("success_once", torch.bool),
                ("_grasp_bonus_paid", torch.bool),
                ("_success_bonus_paid", torch.bool),
            ):
                value = getattr(self, name, None)
                if value is None or value.shape != (self.num_envs,):
                    value = torch.zeros(self.num_envs, dtype=dtype, device=self.device)
                else:
                    value[env_idx] = False
                setattr(self, name, value)
            value = getattr(self, "best_drawer_extension", None)
            if value is None or value.shape != (self.num_envs,):
                value = torch.zeros(self.num_envs, device=self.device)
            else:
                value[env_idx] = 0.0
            self.best_drawer_extension = value

            if hasattr(self, "camera_mount") and self.camera_mount is not None:
                self.camera_mount.set_pose(self.sample_camera_poses(n=b))
            if self.scene.gpu_sim_enabled:
                self.scene._gpu_apply_all()
                self.scene.px.gpu_update_articulation_kinematics()
                self.scene._gpu_fetch_all()

    def _drawer_joint_index(self):
        idx = self.door_joint.active_index
        if torch.is_tensor(idx):
            idx = int(idx.flatten()[0].item())
        return int(idx)

    def _drawer_extension(self):
        return self.door.qpos[:, self._drawer_joint_index()]

    def _drawer_velocity(self):
        return self.door.qvel[:, self._drawer_joint_index()]

    def _get_handle_query_pos(self):
        transform = self.handle_link.pose.to_transformation_matrix()
        local = torch.tensor(
            self.handle_local_query,
            dtype=transform.dtype,
            device=self.device,
        )
        return transform[..., :3, 3] + torch.matmul(
            transform[..., :3, :3], local.view(1, 3, 1)
        ).squeeze(-1)

    def _pad_mid(self):
        left = getattr(self.agent, "finger1_pad", None)
        right = getattr(self.agent, "finger2_pad", None)
        if left is None or right is None:
            return self.agent.tcp_pos
        return 0.5 * (left.pose.p + right.pose.p)

    def _is_handle_grasped(self):
        return self.agent.is_grasping(
            self.handle_link, min_force=self.grasp_min_force, max_angle=100
        ).bool()

    def _touching_table(self):
        touched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for link in self.gripper_links:
            force = self.scene.get_pairwise_contact_forces(link, self.table_scene.table)
            touched |= torch.linalg.norm(force, dim=-1) >= 1e-2
        return touched

    def evaluate(self):
        extension = self._drawer_extension()
        velocity = self._drawer_velocity()
        handle_pos = self._get_handle_query_pos()
        pad_mid = self._pad_mid()
        dist = torch.linalg.norm(handle_pos - pad_mid, dim=-1)
        grasped = self._is_handle_grasped()

        if not hasattr(self, "handle_grasped_once"):
            self.handle_grasped_once = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        if not hasattr(self, "success_once"):
            self.success_once = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        self.handle_grasped_once |= grasped
        success = grasped & (extension >= self.drawer_open_threshold)
        self.success_once |= success
        return {
            "success": success,
            "success_once": self.success_once,
            "is_grasped": grasped,
            "handle_grasped": grasped,
            "handle_grasped_once": self.handle_grasped_once,
            "reached_handle": dist <= self.reach_distance_threshold,
            "pad_mid_to_handle_dist": dist,
            "drawer_extension": extension,
            "drawer_velocity": velocity,
            "drawer_open_fraction": torch.clamp(
                extension / self.drawer_open_threshold, 0.0, 1.0
            ),
            "touching_table": self._touching_table(),
        }

    def get_info(self) -> dict:
        info = {
            "elapsed_steps": self.elapsed_steps
            if not self.gpu_sim_enabled
            else self._elapsed_steps.clone()
        }
        info.update(self.evaluate())
        handle_pos = self._get_handle_query_pos()
        info.update(
            tcp_pos=self.agent.tcp_pos,
            tcp_pose=self.agent.tcp_pose.raw_pose,
            handle_pos=handle_pos,
            tcp_to_handle_pos=handle_pos - self.agent.tcp_pos,
            policy_target_pos=handle_pos,
            cabinet_pose=self.door.pose.raw_pose,
        )
        return info

    def _get_obs_extra(self, info: Dict):
        qpos = self.agent.robot.get_qpos()
        n_arm = len(self.agent.arm_joint_names)
        arm_target = qpos[:, :n_arm]
        rest = self.rest_qpos[:n_arm]
        obs = {"dist_to_rest_qpos": arm_target - rest}
        if self.obs_mode_struct.state:
            obs.update(
                tcp_pos=self.agent.tcp_pos,
                tcp_to_handle_pos=info["handle_pos"] - self.agent.tcp_pos,
                handle_pos=info["handle_pos"],
                drawer_extension=info["drawer_extension"].unsqueeze(-1),
                drawer_velocity=info["drawer_velocity"].unsqueeze(-1),
                handle_grasped=info["handle_grasped"].float().unsqueeze(-1),
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        dist = info["pad_mid_to_handle_dist"]
        grasped = info["handle_grasped"]
        extension = info["drawer_extension"]
        open_fraction = info["drawer_open_fraction"]
        success = info["success"]

        reach_quality = 1.0 - torch.tanh(12.0 * dist)
        reward = 2.0 * reach_quality

        # Closing is useful only in the immediate handle neighbourhood.
        close_command = torch.clamp((action[..., -1] + 1.0) * 0.5, 0.0, 1.0)
        reward += 0.35 * close_command * torch.clamp((0.045 - dist) / 0.025, 0.0, 1.0)

        if not hasattr(self, "_grasp_bonus_paid"):
            self._grasp_bonus_paid = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        grasp_event = grasped & (~self._grasp_bonus_paid)
        self._grasp_bonus_paid |= grasped
        reward = torch.where(grasped, 4.0 + 5.0 * open_fraction, reward)
        reward += 2.0 * grasp_event.float()

        # Episode-best progress is paid only while the handle is currently
        # grasped, preventing panel/finger pushes from becoming a shortcut.
        previous_best = self.best_drawer_extension.clone()
        candidate = torch.where(grasped, extension, previous_best)
        self.best_drawer_extension = torch.maximum(previous_best, candidate)
        progress_delta = torch.clamp(
            self.best_drawer_extension - previous_best, 0.0, 0.012
        )
        reward += 120.0 * progress_delta

        ungrasped_opening = (~grasped) & (extension > 0.003)
        reward -= 4.0 * ungrasped_opening.float() * torch.clamp(
            extension / self.drawer_open_threshold, 0.0, 1.0
        )
        reward -= 0.10 * torch.clamp(torch.abs(info["drawer_velocity"]) / 0.25, 0.0, 2.0)
        reward -= 1.5 * info["touching_table"].float()
        reward -= 0.002 * torch.sum(action[..., :-1] ** 2, dim=-1)

        reward = torch.where(success, torch.full_like(reward, 12.0), reward)
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        return self.compute_dense_reward(obs, action, info) / 12.0
