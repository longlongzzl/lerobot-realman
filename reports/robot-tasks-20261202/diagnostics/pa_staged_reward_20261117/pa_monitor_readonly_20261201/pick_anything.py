"""Static tabletop VisDex grasping using the frozen GraspMove visual pipeline."""
import importlib.util
from pathlib import Path

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.scene_builder.table import TableSceneBuilder

_spec = importlib.util.spec_from_file_location(
    "pick_anything_parent_v52", Path(__file__).with_name("parent_v52.py")
)
parent = importlib.util.module_from_spec(_spec)
import sys
sys.modules[_spec.name] = parent
_spec.loader.exec_module(parent)

TASK_REVISION = "PICK_ANYTHING_V10_FORCE_PENALTY"

from copy import deepcopy
from mani_skill.agents.registration import register_agent
from grasp_logic import GraspEvents, physical_reward, home_reward, table_force_penalty, approach_penalty

@register_agent()
class PickAnythingAbsoluteRobot(parent.RM75Robot):
    uid = "RM75PickAnythingAbsoluteV8"

    @property
    def _controller_configs(self):
        configs = deepcopy(super()._controller_configs)
        g = configs["pd_joint_target_delta_pos"]["gripper"]
        g.use_delta = False
        g.use_target = False
        g.normalize_action = True
        g.lower, g.upper = 0.0, 0.91
        return configs

from visual_domain_randomization import VisualDomainRandomization

@register_env("RM75PickAnything-v1", max_episode_steps=320)
class RM75PickAnythingEnv(VisualDomainRandomization, parent.RM75GraspMoveVisdexEnv):
    SUPPORTED_ROBOTS = ["RM75PickAnythingAbsoluteV8"]
    def __init__(self, *args, asset_root=None, spawn_box_pos=(0.25, 0.05),
                 spawn_box_half_size=0.1, arm_action_scale=0.8, **kwargs):
        # Assets remain in ManiSkill's existing task directory, not duplicated
        # into this experiment. An explicit override supports other servers.
        if asset_root is None:
            import mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras as tasks
            asset_root = Path(tasks.__file__).resolve().parent
        root = Path(asset_root)
        parent.VISDEX_URDF_ROOT = root / "urdf"
        parent.VISDEX_TEXTURE_ROOT = root / "texture"
        self.tabletop_spawn_center = np.asarray(spawn_box_pos, dtype=np.float32)
        self.tabletop_spawn_half_size = parent._as_xy_half_size(spawn_box_half_size)
        if self.tabletop_spawn_center.shape != (2,):
            raise ValueError("spawn_box_pos must contain two coordinates")
        # Conveyor reset archives contain elevated moving-object states and
        # cannot be used as tabletop initial states.
        if float(kwargs.get("reset_state_ratio", 0.0)) != 0.0:
            raise ValueError("PickAnything V1 does not accept conveyor reset archives")
        if kwargs.pop("robot_uids", "RM75PickAnythingAbsoluteV8") != "RM75PickAnythingAbsoluteV8":
            raise ValueError("V6 requires its isolated absolute-gripper robot")
        super().__init__(*args, robot_uids="RM75PickAnythingAbsoluteV8", spawn_box_pos=spawn_box_pos,
                         spawn_box_half_size=spawn_box_half_size,
                         arm_action_scale=arm_action_scale, **kwargs)

    def _register_task_rois(self):
        links = [link for link in self.agent.robot.links
                 if (link.name.split("-")[0] if "-" in link.name else link.name)
                 in parent.GRIPPER_LINK_NAMES]
        if not links:
            raise RuntimeError("No gripper links: ROI registration failed")
        self.gripper_links = links
        self.register_roi_links("gripper", links)
        self.register_roi("object", self.cube)

    def _get_obs_agent(self):
        # Match GraspOnly parent_v35 RGB actor input, including insertion order.
        # Eight measured joint positions; no qvel or TCP pose in actor state.
        qpos = self.agent.robot.get_qpos()
        n_arm = len(self.agent.arm_joint_names)
        obs = dict(qpos=torch.cat([qpos[:, :n_arm], qpos[:, n_arm:n_arm + 1]], dim=-1))
        controller_state = self.agent.controller.get_state()
        if controller_state:
            obs.update(controller=controller_state)
        return obs

    def _get_arm_target_qpos(self):
        controller = getattr(self.agent, "controller", None)
        if controller is not None and hasattr(controller, "qpos"):
            qpos = controller.qpos.clone()
        else:
            qpos = self.agent.robot.get_qpos().clone()
        return qpos[:, :len(self.agent.arm_joint_names)]

    def _get_obs_extra(self, info):
        # GraspOnly uses controller target minus fixed rest, NOT measured arm
        # minus episode initial arm. RGB extra state has precisely seven dims.
        target = self._get_arm_target_qpos()
        obs = dict(dist_to_rest_qpos=target - self.rest_qpos[:target.shape[-1]])
        if self.obs_mode_struct.state:
            obs.update(is_grasped=info["is_grasped"], obj_pose=self.cube.pose.raw_pose,
                       tcp_pos=self.agent.tcp_pos,
                       tcp_to_obj_pos=self._get_object_grasp_point() - self.agent.tcp_pos)
        return obs

    def _load_scene(self, options):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.domain_randomization_config.initial_qpos_noise_scale
        )
        self.table_scene.build()
        model_ids = self._sample_visdex_model_ids_for_scene()
        cfg = self.domain_randomization_config
        if self.domain_randomization:
            scales = parent._per_env_values(self._batched_episode_rng.uniform(
                low=cfg.visdex_scale_multiplier_range[0], high=cfg.visdex_scale_multiplier_range[1],
                size=(self.num_envs,)), self.num_envs).astype(np.float32)
            frictions = parent._per_env_values(self._batched_episode_rng.normal(
                cfg.visdex_friction_mean, cfg.visdex_friction_std, size=(self.num_envs,)),
                self.num_envs).clip(*cfg.visdex_friction_bounds)
        else:
            scales = np.full(self.num_envs, np.mean(cfg.visdex_scale_multiplier_range))
            frictions = np.full(self.num_envs, cfg.visdex_friction_mean)
        scales *= cfg.visdex_scale_factor
        density_factors = np.random.uniform(.8, 1.2, self.num_envs) if self.domain_randomization else np.ones(self.num_envs)
        self.dr_density_factors = density_factors.tolist()
        actors, bounds_list = [], []
        for i, model_id in enumerate(model_ids):
            bounds = self._get_visdex_scaled_bounds(str(model_id), float(scales[i]))
            bounds_list.append(bounds)
            builder = parent._build_local_visdex_builder(
                self.scene, str(model_id), float(scales[i]),
                friction=float(frictions[i]), density=float(cfg.visdex_density * density_factors[i]))
            builder.set_scene_idxs([i])
            builder.initial_pose = sapien.Pose(p=[0, 0, float(-bounds[0, 2]) + 0.002])
            actor = builder.build(name=f"pick-anything-{i}-{model_id}")
            actors.append(actor)
            self.remove_from_state_dict_registry(actor)
        self.cube = Actor.merge(actors, name="visdex")
        self.obj = self.cube
        self.add_to_state_dict_registry(self.cube)
        bounds = torch.as_tensor(np.asarray(bounds_list), device=self.device, dtype=torch.float32)
        self.cube_half_sizes = -bounds[:, 0, 2]
        self.cube_bounds_centers = bounds.mean(dim=1)
        self.cube_grasp_radii = 0.5 * torch.linalg.norm(bounds[:, 1] - bounds[:, 0], dim=-1)
        self.visdex_model_ids = model_ids
        self.visdex_scales = torch.as_tensor(scales, device=self.device)
        self._apply_table_textures()
        self._apply_visdex_textures()
        for actor in (self.agent.robot, self.cube, self.table_scene.table):
            self.remove_object_from_greenscreen(actor)
        for actor in (self.agent.robot, self.table_scene.table):
            self.remove_object_from_greenscreen_table(actor)
        self._register_task_rois()
        self.rest_qpos = torch.tensor(parent.DEFAULT_REST_QPOS, device=self.device)
        self.table_pose = Pose.create_from_pq(p=parent.TABLE_WORLD_POS.tolist(),
                                             q=parent.TABLE_WORLD_QUAT.tolist())
        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose()
        self.camera_mount = builder.build_kinematic("camera_mount")
        self._events = GraspEvents(self.num_envs, self.device)
        self._initial_z = torch.zeros(self.num_envs, device=self.device)

    def _initialize_episode(self, env_idx, options):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            table_height = (torch.rand(b, device=self.device)*2-1)*.005 if self.domain_randomization else torch.zeros(b, device=self.device)
            self.dr_table_height = getattr(self, 'dr_table_height', torch.zeros(self.num_envs, device=self.device))
            self.dr_table_height[env_idx] = table_height
            table_position = self.table_pose.p.to(self.device).repeat(b, 1).clone()
            table_position[:, 2] += table_height
            self.table_scene.table.set_pose(Pose.create_from_pq(p=table_position, q=self.table_pose.q.to(self.device).repeat(b, 1)))
            qpos = self.rest_qpos.repeat(b, 1)
            qpos[:, :7] += torch.randn((b, 7), device=self.device) * self.domain_randomization_config.initial_qpos_noise_scale
            closed_ids = getattr(self, 'closed_start_lanes', [])
            if closed_ids:
                assert qpos.shape[1] == 13 and len(env_idx) == self.num_envs
                selected = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                selected[closed_ids] = True
                qpos[selected[env_idx], 7:] = .91
            self.agent.robot.set_qpos(qpos)
            self.agent.robot.set_qvel(torch.zeros_like(qpos))
            self.agent.robot.set_pose(Pose.create_from_pq(p=[0, 0, 0], q=euler2quat(0, 0, np.pi / 2)))
            self.initial_arm_qpos = getattr(self, "initial_arm_qpos", self.rest_qpos[:7].repeat(self.num_envs, 1))
            self.initial_arm_qpos[env_idx] = qpos[:, :7]
            xy = torch.as_tensor(self.tabletop_spawn_center, device=self.device) + (
                2 * torch.rand((b, 2), device=self.device) - 1
            ) * torch.as_tensor(self.tabletop_spawn_half_size, device=self.device)
            yaw = 2 * np.pi * torch.rand(b, device=self.device)
            quat = torch.zeros((b, 4), device=self.device)
            quat[:, 0], quat[:, 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
            # Place the mesh bottom on z=0 and centre its footprint at sampled XY.
            center = self.cube_bounds_centers[env_idx, :2]
            rotated = torch.stack((torch.cos(yaw) * center[:, 0] - torch.sin(yaw) * center[:, 1],
                                   torch.sin(yaw) * center[:, 0] + torch.cos(yaw) * center[:, 1]), dim=-1)
            xyz = torch.cat((xy - rotated, (self.cube_half_sizes[env_idx] + 0.002 + table_height)[:, None]), dim=-1)
            self.cube.set_pose(Pose.create_from_pq(p=xyz, q=quat))
            self.cube.set_linear_velocity(torch.zeros((b, 3), device=self.device))
            self.cube.set_angular_velocity(torch.zeros((b, 3), device=self.device))
            self._initial_z[env_idx] = xyz[:, 2]
            self._events.reset(env_idx)
            self.camera_mount.set_pose(self.sample_camera_poses(n=b))
            self._reset_visual_randomization(env_idx)

    def _before_control_step(self):
        # No transport velocity, conveyor state machine or return shaping.
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def evaluate(self):
        grasped = self.agent.is_grasping(self.cube)
        forces = [torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, self.cube), dim=-1)
                  for link in (self.agent.finger1_link, self.agent.finger2_link)]
        table_forces = [torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, self.table_scene.table), dim=-1)
                        for link in (self.agent.finger1_link, self.agent.finger2_link)]
        touching = (table_forces[0] >= 0.01) | (table_forces[1] >= 0.01)
        table_force = torch.maximum(table_forces[0], table_forces[1])
        pair = grasped & (forces[0] >= 0.05) & (forces[1] >= 0.05) & ~touching
        pad_height=torch.minimum(self.agent.finger1_pad.pose.p[:,2],self.agent.finger2_pad.pose.p[:,2])-self.dr_table_height
        pad_vz=torch.minimum(self.agent.finger1_pad.linear_velocity[:,2],self.agent.finger2_pad.linear_velocity[:,2])
        descent_cost=approach_penalty(pad_height,pad_vz)
        lifted = self.cube.pose.p[:, 2] - self._initial_z >= 0.04
        center_distance = torch.linalg.norm(
            self._get_object_grasp_point()
            - 0.5 * (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p), dim=-1)
        limits = self.agent.robot.get_qlimits()[0, 7]
        closed = ((self.agent.robot.get_qpos()[:, 7] - limits[0])
                  / (limits[1] - limits[0])).clamp(0, 1)
        valid = torch.isfinite(self.cube.pose.p).all(dim=-1)
        valid &= torch.isfinite(forces[0]) & torch.isfinite(forces[1])
        valid &= torch.isfinite(table_forces[0]) & torch.isfinite(table_forces[1])
        pair &= valid
        events = self._events.update(self._elapsed_steps, pair, pair & lifted)
        home_error, home_bonus = home_reward(self.agent.robot.get_qpos()[:, :7],
                                             self.initial_arm_qpos, pair, self._events.grasp_steps)
        return dict(is_grasped=grasped, reached_object=torch.linalg.norm(self._get_object_grasp_point() - self.agent.tcp_pos, dim=-1) < 0.05,
                    home_error=home_error, home_reward=home_bonus,
                    finger_center_distance=center_distance, gripper_close_fraction=closed,
                    left_object_contact_force=forces[0], right_object_contact_force=forces[1],
                    object_centered=center_distance <= 0.015,
                    centered_close=(center_distance <= 0.015) & (closed >= 0.5),
                    premature_close=(center_distance > 0.045) & (closed >= 0.5) & ~grasped,
                    grasp_bilateral_contact=pair, touching_table=touching,
                    left_table_contact_force_N=table_forces[0],right_table_contact_force_N=table_forces[1],
                    table_contact_force_N=table_force,
                    approach_penalty=descent_cost, pad_height=pad_height, pad_vertical_velocity=pad_vz,
                    table_penalty=table_force_penalty(table_force,touching)/6.0,
                    obj_lifted_2_5cm=self.cube.pose.p[:, 2] - self._initial_z >= 0.025,
                    lifted_4cm=lifted, grasp_event=events["grasp_event"], lift_event=events["lift_event"],
                    grasp_hold_steps=self._events.grasp_steps.clone(),
                    grasp_ever=self._events.grasp_ever.clone(),
                    grasp_lost_before_lift=self._events.grasp_ever & ~self._events.lift_ever & ~pair,
                    lift_ever=self._events.lift_ever.clone(), current_hold=pair & lifted,
                    success=self._events.lift_ever.clone())

    def compute_dense_reward(self, obs, action, info):
        # Preserve V4's mesh-center reach geometry; migrate E's physical terms.
        distance = torch.linalg.norm(self._get_object_grasp_point() - self.agent.tcp_pos, dim=-1)
        height = self.cube.pose.p[:, 2] - self._initial_z
        return physical_reward(distance, height, info) + info['home_reward'] - info['approach_penalty']

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 6.0
