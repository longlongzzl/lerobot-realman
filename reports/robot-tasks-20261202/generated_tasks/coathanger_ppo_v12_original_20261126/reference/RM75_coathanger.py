from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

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
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig


ASSET_ROOT = Path(__file__).resolve().parent
PEGBOARD_REFERENCE_STL = ASSET_ROOT / "coathanger_main.stl"
PEGBOARD_PANEL_STL = ASSET_ROOT / "coathanger_main_part1.stl"
PEGBOARD_BASE_STL = ASSET_ROOT / "coathanger_main_part2.stl"
HOOK_STL = ASSET_ROOT / "coathanger_pothook.stl"
HANGER_STL = ASSET_ROOT / "coathanger_hanger.stl"
STL_SCALE = [0.001, 0.001, 0.001]  # Fusion exports are in millimetres.

# Mesh bounds measured directly from the supplied binary STL files, in mm.
PEGBOARD_BOUNDS_MIN_MM = np.array(
    [314.00586, -111.80215, -119.50319], dtype=np.float32
)
PEGBOARD_BOUNDS_MAX_MM = np.array(
    [555.25891, 247.99998, 10.17092], dtype=np.float32
)
HANGER_BOUNDS_MIN_MM = np.array(
    [-84.86815, 45.58777, 0.0], dtype=np.float32
)
HANGER_BOUNDS_MAX_MM = np.array(
    [344.67664, 224.63892, 10.00174], dtype=np.float32
)
HOOK_BOUNDS_MIN_MM = np.array([0.0, 0.0, 0.0], dtype=np.float32)
HOOK_BOUNDS_MAX_MM = np.array([51.0, 43.42999, 4.75], dtype=np.float32)

# The pegboard STL uses X=board horizontal, Y=up, Z=depth.  The rotation below
# maps those axes to world +Y, +Z, +X.  Negative mesh Z is therefore the base
# direction, toward the robot when the board is placed at positive world X.
PEGBOARD_MODEL_TO_LOCAL_Q = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
PEGBOARD_MODEL_ANCHOR_MM = np.array(
    [
        (PEGBOARD_BOUNDS_MIN_MM[0] + PEGBOARD_BOUNDS_MAX_MM[0]) * 0.5,
        PEGBOARD_BOUNDS_MIN_MM[1],
        0.0,
    ],
    dtype=np.float32,
)
PEGBOARD_VISUAL_LOCAL_P = np.array(
    [
        -PEGBOARD_MODEL_ANCHOR_MM[2],
        -PEGBOARD_MODEL_ANCHOR_MM[0],
        -PEGBOARD_MODEL_ANCHOR_MM[1],
    ],
    dtype=np.float32,
) * 0.001

# Fusion recentered the two separately exported pegboard bodies.  Matching
# their triangle geometry against coathanger_main.stl recovered these exact
# translations back into the original model coordinate system.  Neither part
# requires an additional rotation.
PEGBOARD_PANEL_TO_MODEL_TRANSLATION_MM = np.array(
    [315.19998, 7.999985, 0.0], dtype=np.float32
)
PEGBOARD_BASE_TO_MODEL_TRANSLATION_MM = np.array(
    [314.00586, -111.802155, -119.50319], dtype=np.float32
)


def _pegboard_part_visual_local_p(
    part_to_model_translation_mm: np.ndarray,
) -> np.ndarray:
    # PEGBOARD_MODEL_TO_LOCAL_Q maps model (X, Y, Z) to local (Y, Z, X)
    # axes as local coordinates (Z, X, Y).
    model_translation_in_local_mm = np.array(
        [
            part_to_model_translation_mm[2],
            part_to_model_translation_mm[0],
            part_to_model_translation_mm[1],
        ],
        dtype=np.float32,
    )
    return PEGBOARD_VISUAL_LOCAL_P + model_translation_in_local_mm * 0.001


PEGBOARD_PANEL_VISUAL_LOCAL_P = _pegboard_part_visual_local_p(
    PEGBOARD_PANEL_TO_MODEL_TRANSLATION_MM
)
PEGBOARD_BASE_VISUAL_LOCAL_P = _pegboard_part_visual_local_p(
    PEGBOARD_BASE_TO_MODEL_TRANSLATION_MM
)

# Direct STL component inspection shows two staggered vertical-slot lattices.
# Even lattice: 6 columns x 6 rows.  Odd lattice: 5 columns x 5 rows.  Each
# lattice has 40 mm vertical pitch, yielding 6*5 + 5*4 = 50 adjacent vertical
# pairs for the two mounting tabs.
PEGBOARD_EVEN_HOLE_X_MM = np.array(
    [335.2, 375.2, 415.2, 455.2, 495.2, 535.2], dtype=np.float32
)
PEGBOARD_EVEN_HOLE_Y_MM = np.array(
    [28.0, 68.0, 108.0, 148.0, 188.0, 228.0], dtype=np.float32
)
PEGBOARD_ODD_HOLE_X_MM = np.array(
    [355.2, 395.2, 435.2, 475.2, 515.2], dtype=np.float32
)
PEGBOARD_ODD_HOLE_Y_MM = np.array(
    [48.0, 88.0, 128.0, 168.0, 208.0], dtype=np.float32
)
PEGBOARD_VERTICAL_PAIR_CENTERS_MM = np.array(
    [
        (x, 0.5 * (y0 + y1))
        for x in PEGBOARD_EVEN_HOLE_X_MM
        for y0, y1 in zip(
            PEGBOARD_EVEN_HOLE_Y_MM[:-1],
            PEGBOARD_EVEN_HOLE_Y_MM[1:],
        )
    ]
    + [
        (x, 0.5 * (y0 + y1))
        for x in PEGBOARD_ODD_HOLE_X_MM
        for y0, y1 in zip(
            PEGBOARD_ODD_HOLE_Y_MM[:-1],
            PEGBOARD_ODD_HOLE_Y_MM[1:],
        )
    ],
    dtype=np.float32,
)

# The hook's two mounting tabs span model X and must occupy a vertical pair.
# Map model X -> board-local +Z, model -Y (the long load-bearing hook) ->
# board-local -X toward the side where the pegboard foot/base protrudes, and
# model thickness +Z -> board-local +Y.
HOOK_MODEL_TO_LOCAL_Q = np.array(
    [0.5, -0.5, -0.5, -0.5], dtype=np.float32
)
HOOK_MOUNT_ANCHOR_MM = np.array([25.5, 41.5, 2.375], dtype=np.float32)
HOOK_VISUAL_LOCAL_P = np.array(
    [
        -HOOK_MOUNT_ANCHOR_MM[1],
        -HOOK_MOUNT_ANCHOR_MM[2],
        -HOOK_MOUNT_ANCHOR_MM[0],
    ],
    dtype=np.float32,
) * 0.001

# Actor-local point at the rounded seat of the outward load-bearing hook.
HOOK_SEAT_LOCAL = np.array([-0.0385, 0.003, 0.0], dtype=np.float32)

# The hanger mesh is centred for stable rigid-body dynamics.  Its model XY
# plane is initially parallel to the table and model +Y points toward its hook.
HANGER_MODEL_CENTER_MM = (
    HANGER_BOUNDS_MIN_MM + HANGER_BOUNDS_MAX_MM
) * 0.5
HANGER_VISUAL_LOCAL_P = -HANGER_MODEL_CENTER_MM * 0.001
HANGER_HALF_EXTENTS = (
    HANGER_BOUNDS_MAX_MM - HANGER_BOUNDS_MIN_MM
) * 0.0005
# Approximate centre of the open loop at the top of the hanger, actor-local.
HANGER_HOOK_QUERY_LOCAL = np.array([0.0, 0.072, 0.0], dtype=np.float32)
# Real, thick sections distributed along both long shoulders.  STL mid-plane
# intersections were used to place every point at the cross-section centre,
# not merely on the visible surface.  Ten candidates approximate a continuous
# graspable bar, giving the image policy a broad PickCube-like capture basin
# despite the hanger's uniformly random 360-degree initial yaw.
HANGER_GRASP_QUERY_LOCALS = np.array(
    [
        [0.045, -0.021553, 0.005],
        [0.075, -0.033177, 0.005],
        [0.105, -0.044253, 0.005],
        [0.135, -0.055329, 0.005],
        [0.165, -0.066404, 0.005],
        [-0.045, -0.021555, 0.005],
        [-0.075, -0.033178, 0.005],
        [-0.105, -0.044251, 0.005],
        [-0.135, -0.055324, 0.005],
        [-0.165, -0.066397, 0.005],
    ],
    dtype=np.float32,
)
# Local shoulder tangents.  RM75 TCP local X is orthogonal to the
# finger-closing direction, so matching it to the selected tangent places the
# shoulder between the two finger pads.
HANGER_GRASP_TANGENT_LOCALS = np.array(
    [
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, -0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
        [0.92, 0.39, 0.0],
    ],
    dtype=np.float32,
)
HANGER_GRASP_TANGENT_LOCALS /= np.linalg.norm(
    HANGER_GRASP_TANGENT_LOCALS, axis=1, keepdims=True
)
# Controlled supported-grasp tests showed that the midpoint between the two
# pad markers must sit 4 mm above the physical hanger-bar centre.  The RM75 pad
# midpoint itself is 3.485 mm above the TCP in the validated downward pose, so
# the corresponding TCP target is only 0.515 mm above the bar centre.  V11
# incorrectly used +4 mm for both targets; the mutually inconsistent rewards
# made the policy compromise at a height that still pinched empty space.
HANGER_PAD_CENTER_Z_OFFSET = 0.004
GRIPPER_PAD_CENTER_Z_ABOVE_TCP = 0.003485
HANGER_TCP_PREGRASP_Z_OFFSET = (
    HANGER_PAD_CENTER_Z_OFFSET - GRIPPER_PAD_CENTER_Z_ABOVE_TCP
)
# Measured from the RM75 simulation: fully open and fully closed pad spacing.
GRIPPER_OPEN_WIDTH = 0.1010
GRIPPER_CLOSED_WIDTH = 0.0106

TABLE_WORLD_POS = np.array(
    [-0.12 + 0.737, 0.1, -0.9196429], dtype=np.float32
)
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


def _rotate_vectors(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate batched vectors by wxyz quaternions."""
    if v.ndim == 1:
        v = v.unsqueeze(0).expand(q.shape[0], -1)
    q_vec = q[..., 1:4]
    q_w = q[..., 0:1]
    uv = torch.cross(q_vec, v, dim=-1)
    uuv = torch.cross(q_vec, uv, dim=-1)
    return v + 2.0 * (q_w * uv + uuv)


def _yaw_quaternions(yaw: torch.Tensor) -> torch.Tensor:
    q = torch.zeros((yaw.shape[0], 4), device=yaw.device, dtype=yaw.dtype)
    q[:, 0] = torch.cos(yaw * 0.5)
    q[:, 3] = torch.sin(yaw * 0.5)
    return q


@dataclass
class RM75CoatHangerDomainRandomizationConfig:
    initial_qpos_noise_scale: float = 0.02
    robot_color: Optional[Union[str, Sequence[float]]] = None
    randomize_lighting: bool = True
    max_camera_offset: Sequence[float] = (0.025, 0.025, 0.025)
    camera_target_noise: float = 1e-3
    camera_view_rot_noise: float = 5e-3
    camera_fov_noise: float = np.deg2rad(2)
    use_background_randomlization: bool = True

    # The complete pegboard assembly is turned 90 degrees counter-clockwise
    # in the table XY plane, then given a small placement/yaw perturbation.
    pegboard_spawn_center: Sequence[float] = (0.22, 0.22)
    pegboard_spawn_xy_half_size: Sequence[float] = (0.020, 0.020)
    pegboard_yaw_range: Sequence[float] = (
        np.deg2rad(80.0),
        np.deg2rad(100.0),
    )

    # Use the RM75 StackCube workspace so the hanger starts closer to the arm
    # and remains clearly visible from the standard single-camera view.
    hanger_spawn_center: Sequence[float] = (0.24, 0.00)
    hanger_spawn_xy_half_size: Sequence[float] = (0.015, 0.015)
    # Clearance from the rotated base is enforced using the hanger's projected
    # oriented half-extent, rather than the previous over-conservative circle.
    hanger_pegboard_clearance: float = 0.015
    robot_base_radius: float = 0.065
    hanger_robot_base_clearance: float = 0.010
    # The hanger model's local +Y axis points from its centre toward its own
    # hook.  A full +/-180 degree offset makes the initial yaw uniform over the
    # complete circle while retaining the hook-facing angle as a reference.
    hanger_facing_yaw_noise: Sequence[float] = (
        -np.pi,
        np.pi,
    )

    # PETG-on-PETG initial material estimate.  The range is retained for the
    # later per-environment material-randomization pass after visual validation.
    petg_static_friction: float = 0.40
    petg_dynamic_friction: float = 0.30
    petg_friction_range: Sequence[float] = (0.25, 0.55)
    # The fine COACD hulls still occupy about 1.79x the watertight STL volume.
    # This calibrated collision density yields an effective 53-68 g body,
    # centred on the approximately 60 g printed hanger estimate.
    hanger_effective_density_range: Sequence[float] = (330.0, 410.0)

    # All 50 adjacent vertical pairs from the two staggered hole lattices.
    hook_slot_range: Sequence[int] = (
        0,
        len(PEGBOARD_VERTICAL_PAIR_CENTERS_MM) - 1,
    )

    def dict(self):
        return {k: v for k, v in asdict(self).items()}


@register_env("RM75CoatHangerOnPegboard-v1", max_episode_steps=200)
class RM75CoatHangerOnPegboardEnv(BaseDigitalTwinEnv):
    """Pick a PETG clothes hanger and hang it on a movable pegboard hook."""

    SUPPORTED_ROBOTS = ["RM75"]
    # This digital-twin base class unconditionally post-processes
    # obs["sensor_data"] during reset, so tensor-only state observations are
    # not compatible with the installed 7001 implementation.
    SUPPORTED_OBS_MODES = ["rgb+segmentation"]
    agent: RM75Robot

    def __init__(
        self,
        *args,
        robot_uids="RM75",
        control_mode="pd_joint_target_delta_pos",
        greenscreen_overlay_path=None,
        background_images_dir=None,
        table_texture_dir="",
        domain_randomization_config: Union[
            RM75CoatHangerDomainRandomizationConfig, dict
        ] = RM75CoatHangerDomainRandomizationConfig(),
        domain_randomization=True,
        base_camera_settings=None,
        spawn_box_pos=None,
        spawn_box_half_size=None,
        num_envs=1,
        reconfiguration_freq=None,
        **kwargs,
    ):
        for asset in (
            PEGBOARD_PANEL_STL,
            PEGBOARD_BASE_STL,
            HOOK_STL,
            HANGER_STL,
        ):
            if not asset.exists():
                raise FileNotFoundError(f"Missing coathanger task asset: {asset}")

        self.domain_randomization = bool(domain_randomization)
        self.domain_randomization_config = RM75CoatHangerDomainRandomizationConfig()
        merged = self.domain_randomization_config.dict()
        if isinstance(
            domain_randomization_config, RM75CoatHangerDomainRandomizationConfig
        ):
            self.domain_randomization_config = domain_randomization_config
        elif isinstance(domain_randomization_config, dict):
            common.dict_merge(merged, domain_randomization_config)
            self.domain_randomization_config = dacite.from_dict(
                data_class=RM75CoatHangerDomainRandomizationConfig,
                data=merged,
                config=dacite.Config(strict=True),
            )

        self.use_background_randomlization = (
            self.domain_randomization_config.use_background_randomlization
        )
        self.background_images_dir = background_images_dir
        self.use_table_texture_randomization = bool(table_texture_dir)
        self.table_texture_dir = table_texture_dir if table_texture_dir else None
        # Consume the common 650_dex_env_config.json fields for compatibility.
        # This task keeps its own oriented, collision-safe hanger spawn logic.
        self.spawn_box_pos = spawn_box_pos
        self.spawn_box_half_size = spawn_box_half_size

        # Use the same calibrated baseline as the standard 650 sim2real
        # configuration and the human render camera.
        self.base_camera_settings = dict(
            fov=0.7557,
            pos=[
                0.7035496563941342,
                -0.3293347125034253,
                0.483487136398154,
            ],
            target=[-0.62, 0.415, -0.205],
        )
        if base_camera_settings is not None:
            self.base_camera_settings.update(base_camera_settings)

        if greenscreen_overlay_path is None:
            logger.warning(
                "No greenscreen overlay path provided, no greenscreen will be used"
            )
            self.rgb_overlay_mode = "none"
        else:
            self.rgb_overlay_paths = {"base_camera": greenscreen_overlay_path}

        if reconfiguration_freq is None:
            reconfiguration_freq = 1 if num_envs == 1 else 0

        super().__init__(
            *args,
            robot_uids=robot_uids,
            control_mode=control_mode,
            reconfiguration_freq=reconfiguration_freq,
            num_envs=num_envs,
            **kwargs,
        )

    @property
    def _default_sim_config(self):
        return SimConfig(
            sim_freq=100,
            control_freq=20,
            # The default 20 mm contact offset is twice this hanger's physical
            # thickness and causes the gripper to react before reaching the
            # visible shoulder.  A 2 mm offset preserves robust contact
            # generation without artificially inflating the grasped section.
            scene_config=SceneConfig(
                contact_offset=0.002,
                solver_position_iterations=8,
                solver_velocity_iterations=2,
            ),
            gpu_memory_config=GPUMemoryConfig(
                max_rigid_contact_count=2**21,
                max_rigid_patch_count=2**20,
            ),
        )

    @property
    def _default_sensor_configs(self):
        fov_noise = 0.0
        if self.domain_randomization:
            noise = float(self.domain_randomization_config.camera_fov_noise)
            sampled = np.asarray(
                self._batched_episode_rng.uniform(-noise, noise)
            ).reshape(-1)
            fov_noise = float(sampled[0])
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
        return CameraConfig(
            "render_camera", pose, 512, 512, 0.7557, 0.01, 100
        )

    def _get_obs_sensor_data(self, apply_texture_transforms: bool = True):
        """Add the three ROI boxes even when greenscreen overlay is disabled.

        The installed digital-twin base computes ROI boxes only inside its
        greenscreen branch.  Smoke tests and deployments without an overlay
        use ``rgb_overlay_mode='none'``, so reproduce the same segmentation
        bbox pass here independently of overlay configuration.
        """
        obs = super()._get_obs_sensor_data(apply_texture_transforms)
        ids_by_roi = {}
        for roi_name, links in self._roi_registry.items():
            ids_list = [link.per_scene_id for link in links]
            if ids_list:
                ids_by_roi[roi_name] = torch.unique(
                    torch.concatenate(ids_list)
                )
        self._segmentation_ids_by_roi = ids_by_roi

        for camera_data in obs.values():
            segmentation = camera_data.get("segmentation")
            if segmentation is None:
                continue
            actor_seg = segmentation[..., 0]
            height, width = actor_seg.shape[-2], actor_seg.shape[-1]
            roi_bboxes = {}
            pad = 3
            for roi_name, ids in ids_by_roi.items():
                ids = ids.to(actor_seg.device)
                bbox = self._mask_to_bbox(
                    torch.isin(actor_seg, ids).float()
                )
                bbox[:, 0] = (bbox[:, 0] - pad).clamp(min=0)
                bbox[:, 1] = (bbox[:, 1] - pad).clamp(min=0)
                bbox[:, 2] = (bbox[:, 2] + pad).clamp(max=height)
                bbox[:, 3] = (bbox[:, 3] + pad).clamp(max=width)
                roi_bboxes[roi_name] = bbox
            camera_data["roi_bboxes"] = roi_bboxes
        return obs

    def _load_agent(self, options: dict):
        super()._load_agent(
            options,
            sapien.Pose(p=[0, 0, 0], q=euler2quat(0, 0, np.pi / 2)),
            build_separate=bool(
                self.domain_randomization
                and self.domain_randomization_config.robot_color == "random"
            ),
        )

    def _load_lighting(self, options: dict):
        if self.domain_randomization and self.domain_randomization_config.randomize_lighting:
            for scene_idx, sub_scene in enumerate(self.scene.sub_scenes):
                intensity = float(
                    np.asarray(
                        self._batched_episode_rng[scene_idx].uniform(0.2, 0.5)
                    ).reshape(-1)[0]
                )
                sub_scene.render_system.ambient_light = [
                    intensity,
                    intensity,
                    intensity,
                ]
        else:
            self.scene.set_ambient_light([0.3, 0.3, 0.3])
        self.scene.add_directional_light(
            [1, 1, -1],
            [1, 1, 1],
            shadow=False,
            shadow_scale=5,
            shadow_map_size=2048,
        )
        self.scene.add_directional_light([0, 0, -1], [1, 1, 1])

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self)
        self.table_scene.build()

        petg_material = sapien.pysapien.physx.PhysxMaterial(
            static_friction=float(
                self.domain_randomization_config.petg_static_friction
            ),
            dynamic_friction=float(
                self.domain_randomization_config.petg_dynamic_friction
            ),
            restitution=0.0,
        )

        pegboard_panel_visual_material = sapien.render.RenderMaterial(
            base_color=[0.92, 0.92, 0.90, 1.0],
            roughness=0.65,
            specular=0.15,
        )
        pegboard_base_visual_material = sapien.render.RenderMaterial(
            base_color=[0.35, 0.36, 0.38, 1.0],
            roughness=0.65,
            specular=0.15,
        )
        hook_visual_material = sapien.render.RenderMaterial(
            base_color=[0.42, 0.43, 0.45, 1.0],
            roughness=0.55,
            specular=0.18,
        )
        hanger_visual_material = sapien.render.RenderMaterial(
            base_color=[0.38, 0.39, 0.41, 1.0],
            roughness=0.55,
            specular=0.18,
        )

        # Pegboard: render the recentered panel and base meshes with their
        # recovered poses and separate colors.  Collision remains the same
        # inexpensive primitive approximation used by the original one-piece
        # visual mesh.
        builder = self.scene.create_actor_builder()
        builder.add_visual_from_file(
            filename=str(PEGBOARD_PANEL_STL),
            pose=sapien.Pose(
                p=PEGBOARD_PANEL_VISUAL_LOCAL_P.tolist(),
                q=PEGBOARD_MODEL_TO_LOCAL_Q.tolist(),
            ),
            scale=STL_SCALE,
            material=pegboard_panel_visual_material,
        )
        builder.add_visual_from_file(
            filename=str(PEGBOARD_BASE_STL),
            pose=sapien.Pose(
                p=PEGBOARD_BASE_VISUAL_LOCAL_P.tolist(),
                q=PEGBOARD_MODEL_TO_LOCAL_Q.tolist(),
            ),
            scale=STL_SCALE,
            material=pegboard_base_visual_material,
        )
        builder.add_box_collision(
            pose=sapien.Pose(p=[0.0015, 0.0, 0.236]),
            half_size=[0.0015, 0.116, 0.124],
            material=petg_material,
        )
        builder.add_box_collision(
            pose=sapien.Pose(p=[-0.060, 0.0, 0.008]),
            half_size=[0.060, 0.120, 0.008],
            material=petg_material,
        )
        builder.add_box_collision(
            pose=sapien.Pose(p=[-0.004, -0.110, 0.062]),
            half_size=[0.008, 0.006, 0.062],
            material=petg_material,
        )
        builder.add_box_collision(
            pose=sapien.Pose(p=[-0.004, 0.110, 0.062]),
            half_size=[0.008, 0.006, 0.062],
            material=petg_material,
        )
        builder.initial_pose = sapien.Pose()
        self.pegboard = builder.build_kinematic(name="pegboard")

        # Hook: exact visual plus COACD convex decomposition.  Its actor origin
        # is the midpoint of the two small mounting hooks.
        builder = self.scene.create_actor_builder()
        hook_local_pose = sapien.Pose(
            p=HOOK_VISUAL_LOCAL_P.tolist(),
            q=HOOK_MODEL_TO_LOCAL_Q.tolist(),
        )
        builder.add_multiple_convex_collisions_from_file(
            filename=str(HOOK_STL),
            pose=hook_local_pose,
            scale=STL_SCALE,
            decomposition="coacd",
            material=petg_material,
        )
        builder.add_visual_from_file(
            filename=str(HOOK_STL),
            pose=hook_local_pose,
            scale=STL_SCALE,
            material=hook_visual_material,
        )
        builder.initial_pose = sapien.Pose()
        self.hook = builder.build_kinematic(name="pegboard_hook")

        # Hanger: dynamic PETG body.  The local mesh is centred before both
        # collision decomposition and rendering.
        density_range = (
            self.domain_randomization_config.hanger_effective_density_range
        )
        hanger_density = float(
            (float(density_range[0]) + float(density_range[1])) * 0.5
        )
        builder = self.scene.create_actor_builder()
        hanger_local_pose = sapien.Pose(p=HANGER_VISUAL_LOCAL_P.tolist())
        builder.add_multiple_convex_collisions_from_file(
            filename=str(HANGER_STL),
            pose=hanger_local_pose,
            scale=STL_SCALE,
            decomposition="coacd",
            # The default threshold creates only five large hulls and fills
            # much of the triangular opening.  This setting produces about 14
            # smaller hulls while remaining practical for vectorized training.
            decomposition_params=dict(
                threshold=0.01,
                max_convex_hull=32,
                preprocess_resolution=50,
                resolution=4000,
                mcts_nodes=20,
                mcts_iterations=200,
                mcts_max_depth=4,
                merge=False,
                seed=0,
            ),
            density=hanger_density,
            material=petg_material,
        )
        builder.add_visual_from_file(
            filename=str(HANGER_STL),
            pose=hanger_local_pose,
            scale=STL_SCALE,
            material=hanger_visual_material,
        )
        builder.initial_pose = sapien.Pose(
            p=[0.24, 0.00, float(HANGER_HALF_EXTENTS[2]) + 0.001]
        )
        self.hanger = builder.build(name="hanger")

        self.rest_qpos = torch.tensor(
            DEFAULT_REST_QPOS, device=self.device, dtype=torch.float32
        )
        self.table_pose = Pose.create_from_pq(
            p=TABLE_WORLD_POS.tolist(),
            q=euler2quat(0, 0, np.pi / 2),
            device=self.device,
        )

        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose()
        self.camera_mount = builder.build_kinematic("camera_mount")

        gripper_link_names = (
            "gripper_Left_1_Link",
            "gripper_Left_Support_Link",
            "gripper_Left_2_Link",
            "gripper_Right_1_Link",
            "gripper_Right_Support_Link",
            "gripper_Right_2_Link",
        )
        gripper_links = [
            link
            for link in self.agent.robot.links
            if (
                link.name.split("-")[0] if "-" in link.name else link.name
            )
            in gripper_link_names
        ]
        # BaseDigitalTwinEnv stores this registry at class scope; clear stale
        # entries from other tasks before defining this task's three ROIs.
        self._roi_registry = {}
        self._segmentation_ids_by_roi = {}
        self.register_roi_links("gripper", gripper_links)
        self.register_roi("object", self.hanger)
        self.register_roi("hook", self.hook)

        self.remove_object_from_greenscreen(self.agent.robot)
        self.remove_object_from_greenscreen(self.pegboard)
        self.remove_object_from_greenscreen(self.hook)
        self.remove_object_from_greenscreen(self.hanger)
        self.remove_object_from_greenscreen(self.table_scene.table)
        self.remove_object_from_greenscreen_table(self.agent.robot)
        self.remove_object_from_greenscreen_table(self.pegboard)
        self.remove_object_from_greenscreen_table(self.hook)
        self.remove_object_from_greenscreen_table(self.table_scene.table)

        self._stable_hang_steps = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        self._has_been_grasped = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._hook_slot_indices = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )

        if self.domain_randomization_config.robot_color is not None:
            for link in self.agent.robot.links:
                for env_i, obj in enumerate(getattr(link, "_objs", [])):
                    render_body = obj.entity.find_component_by_type(
                        RenderBodyComponent
                    )
                    if render_body is None:
                        continue
                    for render_shape in render_body.render_shapes:
                        for part in render_shape.parts:
                            color = self.domain_randomization_config.robot_color
                            if self.domain_randomization and color == "random":
                                g = float(
                                    self._batched_episode_rng[env_i].uniform(
                                        low=0.2, high=0.8
                                    )
                                )
                                part.material.set_base_color([g, g, g, 1.0])
                            else:
                                part.material.set_base_color(list(color) + [1.0])

    def sample_camera_poses(self, n: int):
        settings = self.base_camera_settings
        if self.domain_randomization:
            settings["pos"] = common.to_tensor(
                settings["pos"], device=self.device
            )
            settings["target"] = common.to_tensor(
                settings["target"], device=self.device
            )
            camera_offset = common.to_tensor(
                self.domain_randomization_config.max_camera_offset,
                device=self.device,
            )
            eyes = randomization.camera.make_camera_rectangular_prism(
                n,
                scale=camera_offset,
                center=settings["pos"],
                theta=0,
                device=self.device,
            )
            return randomization.camera.noised_look_at(
                eyes,
                target=settings["target"],
                # Match StackCube: randomize the camera position only.
                look_at_noise=0.0,
                view_axis_rot_noise=0.0,
                device=self.device,
            )
        return sapien_utils.look_at(
            eye=settings["pos"],
            target=settings["target"],
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            env_idx = env_idx.long().flatten()
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.table_scene.table.set_pose(self.table_pose)

            fixed_robot_pose = Pose.create_from_pq(
                p=[0, 0, 0],
                q=euler2quat(0, 0, np.pi / 2),
                device=self.device,
            )
            self.agent.robot.set_pose(fixed_robot_pose)
            qpos_all = self.agent.robot.get_qpos().clone()
            qpos_all[env_idx] = self.rest_qpos.unsqueeze(0).expand(b, -1)
            if self.domain_randomization:
                qpos_all[env_idx] += (
                    torch.randn_like(qpos_all[env_idx])
                    * self.domain_randomization_config.initial_qpos_noise_scale
                )
            self.agent.robot.set_qpos(qpos_all)

            cfg = self.domain_randomization_config
            board_center = torch.tensor(
                cfg.pegboard_spawn_center,
                device=self.device,
                dtype=torch.float32,
            )
            board_half = torch.tensor(
                cfg.pegboard_spawn_xy_half_size,
                device=self.device,
                dtype=torch.float32,
            )
            board_xy = board_center.unsqueeze(0).expand(b, -1).clone()
            if self.domain_randomization:
                board_xy += (
                    torch.rand((b, 2), device=self.device) * 2.0 - 1.0
                ) * board_half
                board_yaw = torch.empty((b,), device=self.device).uniform_(
                    float(cfg.pegboard_yaw_range[0]),
                    float(cfg.pegboard_yaw_range[1]),
                )
            else:
                board_yaw = torch.full(
                    (b,),
                    0.5
                    * (
                        float(cfg.pegboard_yaw_range[0])
                        + float(cfg.pegboard_yaw_range[1])
                    ),
                    device=self.device,
                )

            board_p = torch.zeros((b, 3), device=self.device)
            board_p[:, :2] = board_xy
            board_q = _yaw_quaternions(board_yaw)

            board_pose_all = self.pegboard.pose.raw_pose.clone().to(self.device)
            board_pose_all[env_idx, :3] = board_p
            board_pose_all[env_idx, 3:7] = board_q
            self.pegboard.set_pose(
                Pose.create_from_pq(
                    board_pose_all[:, :3], board_pose_all[:, 3:7]
                )
            )

            slot_low, slot_high = int(cfg.hook_slot_range[0]), int(
                cfg.hook_slot_range[1]
            )
            if self.domain_randomization:
                slot_indices = torch.randint(
                    slot_low,
                    slot_high + 1,
                    (b,),
                    device=self.device,
                )
            else:
                slot_indices = torch.full(
                    (b,),
                    (slot_low + slot_high) // 2,
                    device=self.device,
                )
            self._hook_slot_indices[env_idx] = slot_indices

            pair_centers_mm = torch.tensor(
                PEGBOARD_VERTICAL_PAIR_CENTERS_MM,
                device=self.device,
                dtype=torch.float32,
            )
            selected_pair_centers_mm = pair_centers_mm[slot_indices]
            board_anchor_x = float(PEGBOARD_MODEL_ANCHOR_MM[0])
            board_anchor_y = float(PEGBOARD_MODEL_ANCHOR_MM[1])
            hook_local = torch.zeros((b, 3), device=self.device)
            hook_local[:, 0] = -0.003
            hook_local[:, 1] = (
                selected_pair_centers_mm[:, 0] - board_anchor_x
            ) * 0.001
            hook_local[:, 2] = (
                selected_pair_centers_mm[:, 1] - board_anchor_y
            ) * 0.001
            hook_p = board_p + _rotate_vectors(board_q, hook_local)

            hook_pose_all = self.hook.pose.raw_pose.clone().to(self.device)
            hook_pose_all[env_idx, :3] = hook_p
            hook_pose_all[env_idx, 3:7] = board_q
            self.hook.set_pose(
                Pose.create_from_pq(
                    hook_pose_all[:, :3], hook_pose_all[:, 3:7]
                )
            )

            hanger_center = torch.tensor(
                cfg.hanger_spawn_center,
                device=self.device,
                dtype=torch.float32,
            )
            hanger_half = torch.tensor(
                cfg.hanger_spawn_xy_half_size,
                device=self.device,
                dtype=torch.float32,
            )
            hanger_p = torch.zeros((b, 3), device=self.device)
            hanger_p[:, :2] = hanger_center.unsqueeze(0).expand(b, -1)
            if self.domain_randomization:
                hanger_p[:, :2] += (
                    torch.rand((b, 2), device=self.device) * 2.0 - 1.0
                ) * hanger_half
                hanger_yaw_noise = torch.empty(
                    (b,), device=self.device
                ).uniform_(
                    float(cfg.hanger_facing_yaw_noise[0]),
                    float(cfg.hanger_facing_yaw_noise[1]),
                )
            else:
                hanger_yaw_noise = torch.zeros((b,), device=self.device)

            hanger_to_hook_xy = hook_p[:, :2] - hanger_p[:, :2]
            hook_direction_angle = torch.atan2(
                hanger_to_hook_xy[:, 1],
                hanger_to_hook_xy[:, 0],
            )
            # A yaw of zero leaves model +Y along world +Y.  Subtract pi/2
            # so model +Y, rather than model +X, follows the target angle.
            hanger_yaw = (
                hook_direction_angle - np.pi / 2 + hanger_yaw_noise
            )
            hanger_q = _yaw_quaternions(hanger_yaw)

            # In board-local coordinates the base occupies X=[-0.12, 0.0].
            # Project the oriented hanger rectangle onto that same axis and,
            # only when required, move it toward local -X by the exact overlap
            # plus a small gap.  This keeps it close without allowing a spawn
            # intersection after either object's yaw randomization.
            local_x = torch.zeros((b, 3), device=self.device)
            local_x[:, 0] = 1.0
            local_y = torch.zeros((b, 3), device=self.device)
            local_y[:, 1] = 1.0
            board_x_world = _rotate_vectors(board_q, local_x)
            hanger_x_world = _rotate_vectors(hanger_q, local_x)
            hanger_y_world = _rotate_vectors(hanger_q, local_y)
            hanger_radius_on_board_x = (
                torch.abs(
                    torch.sum(hanger_x_world * board_x_world, dim=-1)
                )
                * float(HANGER_HALF_EXTENTS[0])
                + torch.abs(
                    torch.sum(hanger_y_world * board_x_world, dim=-1)
                )
                * float(HANGER_HALF_EXTENTS[1])
            )
            hanger_from_board_xy = hanger_p[:, :2] - board_p[:, :2]
            hanger_center_on_board_x = torch.sum(
                hanger_from_board_xy * board_x_world[:, :2],
                dim=-1,
            )
            maximum_safe_center = (
                -0.120
                - hanger_radius_on_board_x
                - float(cfg.hanger_pegboard_clearance)
            )
            correction = torch.clamp(
                hanger_center_on_board_x - maximum_safe_center,
                min=0.0,
            )
            hanger_p[:, :2] -= correction.unsqueeze(-1) * board_x_world[:, :2]

            # The hanger is intentionally spawned close to the robot.  Its
            # 360-degree yaw means a fixed centre-distance threshold is either
            # unsafe or unnecessarily conservative, so project the oriented
            # hanger rectangle onto the radial direction from the robot base
            # and push outward only by the exact amount required.
            radial_distance = torch.linalg.norm(hanger_p[:, :2], dim=-1)
            radial_dir = torch.zeros((b, 3), device=self.device)
            radial_dir[:, :2] = hanger_p[:, :2] / torch.clamp(
                radial_distance.unsqueeze(-1), min=1e-6
            )
            hanger_radius_toward_robot = (
                torch.abs(
                    torch.sum(hanger_x_world * radial_dir, dim=-1)
                )
                * float(HANGER_HALF_EXTENTS[0])
                + torch.abs(
                    torch.sum(hanger_y_world * radial_dir, dim=-1)
                )
                * float(HANGER_HALF_EXTENTS[1])
            )
            minimum_robot_clearance_radius = (
                float(cfg.robot_base_radius)
                + hanger_radius_toward_robot
                + float(cfg.hanger_robot_base_clearance)
            )
            robot_clearance_correction = torch.clamp(
                minimum_robot_clearance_radius - radial_distance,
                min=0.0,
            )
            hanger_p[:, :2] += (
                robot_clearance_correction.unsqueeze(-1)
                * radial_dir[:, :2]
            )
            hanger_p[:, 2] = float(HANGER_HALF_EXTENTS[2]) + 0.001

            hanger_pose_all = self.hanger.pose.raw_pose.clone().to(self.device)
            hanger_pose_all[env_idx, :3] = hanger_p
            hanger_pose_all[env_idx, 3:7] = hanger_q
            self.hanger.set_pose(
                Pose.create_from_pq(
                    hanger_pose_all[:, :3], hanger_pose_all[:, 3:7]
                )
            )
            hanger_linear_velocity = self.hanger.linear_velocity.clone()
            hanger_angular_velocity = self.hanger.angular_velocity.clone()
            hanger_linear_velocity[env_idx] = 0.0
            hanger_angular_velocity[env_idx] = 0.0
            self.hanger.linear_velocity = hanger_linear_velocity
            self.hanger.angular_velocity = hanger_angular_velocity

            self._stable_hang_steps[env_idx] = 0
            self._has_been_grasped[env_idx] = False

            self.camera_mount.set_pose(
                self.sample_camera_poses(n=self.num_envs)
            )

            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()
                self.scene._gpu_fetch_all()

    def _before_control_step(self):
        if self.domain_randomization:
            self.camera_mount.set_pose(
                self.sample_camera_poses(n=self.num_envs)
            )
            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()

    def _after_control_step(self):
        metrics = self._compute_hang_metrics()
        self._has_been_grasped |= metrics["is_grasped"]
        stable_now = (
            metrics["hanging_candidate"]
            & metrics["hanger_static"]
            & (~metrics["is_grasped"])
        )
        self._stable_hang_steps = torch.where(
            stable_now,
            torch.clamp(self._stable_hang_steps + 1, max=10),
            torch.zeros_like(self._stable_hang_steps),
        )

    def _get_obs_agent(self):
        agent_qpos = self.agent.robot.get_qpos()
        obs = dict(
            qpos=torch.cat(
                [
                    agent_qpos[:, : len(self.agent.arm_joint_names)],
                    agent_qpos[
                        :, len(self.agent.arm_joint_names)
                    ].unsqueeze(-1),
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

    def _world_point_from_actor(
        self, actor, local_point: np.ndarray
    ) -> torch.Tensor:
        local = torch.tensor(
            local_point, device=self.device, dtype=torch.float32
        )
        return actor.pose.p + _rotate_vectors(actor.pose.q, local)

    def _compute_hang_metrics(self) -> Dict[str, torch.Tensor]:
        is_grasped = self.agent.is_grasping(self.hanger)
        grasp_candidates = torch.stack(
            [
                self._world_point_from_actor(self.hanger, local_point)
                for local_point in HANGER_GRASP_QUERY_LOCALS
            ],
            dim=1,
        )
        pad_target_offset = torch.tensor(
            [0.0, 0.0, HANGER_PAD_CENTER_Z_OFFSET],
            device=self.device,
            dtype=torch.float32,
        )
        tcp_target_offset = torch.tensor(
            [0.0, 0.0, HANGER_TCP_PREGRASP_Z_OFFSET],
            device=self.device,
            dtype=torch.float32,
        )
        pad_target_candidates = (
            grasp_candidates + pad_target_offset[None, None, :]
        )
        tcp_pregrasp_candidates = (
            grasp_candidates + tcp_target_offset[None, None, :]
        )
        grasp_candidate_distances = torch.linalg.norm(
            tcp_pregrasp_candidates
            - self.agent.tcp_pos[:, None, :],
            dim=-1,
        )
        grasp_candidate_index = torch.argmin(
            grasp_candidate_distances, dim=1
        )
        env_index = torch.arange(self.num_envs, device=self.device)
        hanger_grasp_pos = grasp_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_pregrasp_pos = tcp_pregrasp_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_pad_target_pos = pad_target_candidates[
            env_index, grasp_candidate_index
        ]
        hanger_hook_pos = self._world_point_from_actor(
            self.hanger, HANGER_HOOK_QUERY_LOCAL
        )
        hook_seat_pos = self._world_point_from_actor(
            self.hook, HOOK_SEAT_LOCAL
        )
        hook_distance = torch.linalg.norm(
            hanger_hook_pos - hook_seat_pos, dim=-1
        )
        tcp_to_grasp_dist = grasp_candidate_distances[
            env_index, grasp_candidate_index
        ]

        tcp_approach_axis = _rotate_vectors(
            self.agent.tcp_pose.q,
            torch.tensor([0.0, 0.0, 1.0], device=self.device),
        )
        tcp_bar_axis = _rotate_vectors(
            self.agent.tcp_pose.q,
            torch.tensor([1.0, 0.0, 0.0], device=self.device),
        )
        grasp_tangent_candidates = torch.stack(
            [
                _rotate_vectors(
                    self.hanger.pose.q,
                    torch.tensor(
                        local_tangent,
                        device=self.device,
                        dtype=torch.float32,
                    ),
                )
                for local_tangent in HANGER_GRASP_TANGENT_LOCALS
            ],
            dim=1,
        )
        hanger_grasp_tangent = grasp_tangent_candidates[
            env_index, grasp_candidate_index
        ]

        left_finger_force_vec = self.scene.get_pairwise_contact_forces(
            self.agent.finger1_link, self.hanger
        )
        right_finger_force_vec = self.scene.get_pairwise_contact_forces(
            self.agent.finger2_link, self.hanger
        )
        left_finger_contact_force = torch.linalg.norm(
            left_finger_force_vec, dim=-1
        )
        right_finger_contact_force = torch.linalg.norm(
            right_finger_force_vec, dim=-1
        )
        # Smooth partial-contact signals bridge the gap between reaching and
        # the stricter two-finger is_grasping() predicate (>=0.5 N per side).
        left_finger_contact_score = torch.tanh(
            left_finger_contact_force / 0.5
        )
        right_finger_contact_score = torch.tanh(
            right_finger_contact_force / 0.5
        )
        gripper_width = torch.linalg.norm(
            self.agent.finger1_pad.pose.p
            - self.agent.finger2_pad.pose.p,
            dim=-1,
        )
        finger_center = 0.5 * (
            self.agent.finger1_pad.pose.p
            + self.agent.finger2_pad.pose.p
        )
        finger_center_to_grasp_dist = torch.linalg.norm(
            finger_center - hanger_pad_target_pos,
            dim=-1,
        )
        left_pad_to_grasp_dist = torch.linalg.norm(
            self.agent.finger1_pad.pose.p - hanger_pad_target_pos,
            dim=-1,
        )
        right_pad_to_grasp_dist = torch.linalg.norm(
            self.agent.finger2_pad.pose.p - hanger_pad_target_pos,
            dim=-1,
        )
        finger_grasp_imbalance = torch.abs(
            left_pad_to_grasp_dist - right_pad_to_grasp_dist
        )
        gripper_close_progress = torch.clamp(
            (GRIPPER_OPEN_WIDTH - gripper_width)
            / (GRIPPER_OPEN_WIDTH - GRIPPER_CLOSED_WIDTH),
            min=0.0,
            max=1.0,
        )
        # TCP local +Z points downward in the validated RM75 grasp pose.
        # Using abs() here previously rewarded an upside-down gripper equally.
        grasp_top_down_score = (-tcp_approach_axis[:, 2]).clamp(0.0, 1.0)
        grasp_axis_alignment = torch.abs(
            torch.sum(tcp_bar_axis * hanger_grasp_tangent, dim=-1)
        ).clamp(0.0, 1.0)
        pregrasp_alignment = (
            grasp_top_down_score * grasp_axis_alignment
        )

        hanger_local_y = torch.tensor(
            [0.0, 1.0, 0.0], device=self.device
        )
        hanger_local_z = torch.tensor(
            [0.0, 0.0, 1.0], device=self.device
        )
        board_front_normal = torch.tensor(
            [-1.0, 0.0, 0.0], device=self.device
        )
        hanger_up_axis = _rotate_vectors(
            self.hanger.pose.q, hanger_local_y
        )
        hanger_plane_normal = _rotate_vectors(
            self.hanger.pose.q, hanger_local_z
        )
        board_normal_world = _rotate_vectors(
            self.pegboard.pose.q, board_front_normal
        )
        upright_score = hanger_up_axis[:, 2].clamp(-1.0, 1.0)
        plane_alignment = torch.abs(
            torch.sum(hanger_plane_normal * board_normal_world, dim=-1)
        ).clamp(0.0, 1.0)

        hook_contact_force_vec = self.scene.get_pairwise_contact_forces(
            self.hanger, self.hook
        )
        hook_contact_force = torch.linalg.norm(
            hook_contact_force_vec, dim=-1
        )
        hook_contact = hook_contact_force >= 0.02

        table_contact_force_vec = self.scene.get_pairwise_contact_forces(
            self.hanger, self.table_scene.table
        )
        table_contact_force = torch.linalg.norm(
            table_contact_force_vec, dim=-1
        )
        hanger_touching_table = table_contact_force >= 0.02
        left_gripper_table_force = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(
                self.agent.finger1_link, self.table_scene.table
            ),
            dim=-1,
        )
        right_gripper_table_force = torch.linalg.norm(
            self.scene.get_pairwise_contact_forces(
                self.agent.finger2_link, self.table_scene.table
            ),
            dim=-1,
        )
        gripper_table_contact_force = (
            left_gripper_table_force + right_gripper_table_force
        )
        gripper_touching_table = (
            gripper_table_contact_force >= 5.0
        )

        local_axes = []
        for axis in (
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ):
            local_axes.append(
                _rotate_vectors(
                    self.hanger.pose.q,
                    torch.tensor(axis, device=self.device),
                )
            )
        world_z_extent = (
            local_axes[0][:, 2].abs() * float(HANGER_HALF_EXTENTS[0])
            + local_axes[1][:, 2].abs() * float(HANGER_HALF_EXTENTS[1])
            + local_axes[2][:, 2].abs() * float(HANGER_HALF_EXTENTS[2])
        )
        hanger_bottom_z = self.hanger.pose.p[:, 2] - world_z_extent

        hanger_linear_speed = torch.linalg.norm(
            self.hanger.linear_velocity, dim=-1
        )
        hanger_angular_speed = torch.linalg.norm(
            self.hanger.angular_velocity, dim=-1
        )
        hanger_static = (
            (hanger_linear_speed < 0.03)
            & (hanger_angular_speed < 0.5)
        )

        inserted_geometry = (
            (hook_distance < 0.025)
            & (upright_score > 0.55)
            & (plane_alignment > 0.55)
        )
        hanging_candidate = (
            inserted_geometry
            & hook_contact
            & (~hanger_touching_table)
            & (hanger_bottom_z > 0.01)
        )

        tcp_to_hanger_dist = torch.linalg.norm(
            self.hanger.pose.p - self.agent.tcp_pos, dim=-1
        )
        # Measure lift from the lowest point of the oriented hanger, not its
        # centre of mass.  A tilted hanger can raise its centre while its
        # lower shoulder is still on the table; using the COM here rewarded
        # that table-supported rotation as if it were a real pick-up.
        hanger_lift_height = torch.clamp(
            hanger_bottom_z - 0.001,
            min=0.0,
        )

        return {
            "is_grasped": is_grasped,
            "hanger_grasp_pos": hanger_grasp_pos,
            "hanger_pregrasp_pos": hanger_pregrasp_pos,
            "hanger_pad_target_pos": hanger_pad_target_pos,
            "grasp_candidate_index": grasp_candidate_index,
            "tcp_to_grasp_dist": tcp_to_grasp_dist,
            "grasp_top_down_score": grasp_top_down_score,
            "grasp_axis_alignment": grasp_axis_alignment,
            "pregrasp_alignment": pregrasp_alignment,
            "left_finger_contact_force": left_finger_contact_force,
            "right_finger_contact_force": right_finger_contact_force,
            "left_finger_contact_score": left_finger_contact_score,
            "right_finger_contact_score": right_finger_contact_score,
            "gripper_width": gripper_width,
            "gripper_close_progress": gripper_close_progress,
            "finger_center_to_grasp_dist": finger_center_to_grasp_dist,
            "finger_grasp_imbalance": finger_grasp_imbalance,
            "hanger_hook_pos": hanger_hook_pos,
            "hook_seat_pos": hook_seat_pos,
            "hook_distance": hook_distance,
            "upright_score": upright_score,
            "plane_alignment": plane_alignment,
            "hook_contact_force": hook_contact_force,
            "hook_contact": hook_contact,
            "table_contact_force": table_contact_force,
            "hanger_touching_table": hanger_touching_table,
            "gripper_table_contact_force": gripper_table_contact_force,
            "gripper_touching_table": gripper_touching_table,
            "hanger_bottom_z": hanger_bottom_z,
            "hanger_linear_speed": hanger_linear_speed,
            "hanger_angular_speed": hanger_angular_speed,
            "hanger_static": hanger_static,
            "inserted_geometry": inserted_geometry,
            "hanging_candidate": hanging_candidate,
            "tcp_to_hanger_dist": tcp_to_hanger_dist,
            "hanger_lift_height": hanger_lift_height,
        }

    def evaluate(self):
        info = self._compute_hang_metrics()
        success = self._stable_hang_steps >= 10
        info.update(
            stable_hang_steps=self._stable_hang_steps.clone(),
            has_been_grasped=self._has_been_grasped.clone(),
            success=success,
        )
        return info

    def get_info(self) -> dict:
        info = dict(
            elapsed_steps=(
                self.elapsed_steps
                if not self.gpu_sim_enabled
                else self._elapsed_steps.clone()
            )
        )
        info.update(self.evaluate())
        info.update(
            hanger_pose=self.hanger.pose.raw_pose,
            hook_pose=self.hook.pose.raw_pose,
            pegboard_pose=self.pegboard.pose.raw_pose,
            hook_slot_index=self._hook_slot_indices.clone(),
            tcp_pose=self.agent.tcp_pose.raw_pose,
            tcp_to_hanger_pos=self.hanger.pose.p - self.agent.tcp_pos,
        )
        return info

    def _get_obs_extra(self, info: Dict):
        arm_target_qpos = self._get_arm_target_qpos()
        rest_arm = self.rest_qpos[: arm_target_qpos.shape[-1]]
        obs = dict(dist_to_rest_qpos=arm_target_qpos - rest_arm)
        if self.obs_mode_struct.state:
            obs.update(
                is_grasped=info["is_grasped"],
                obj_pose=self.hanger.pose.raw_pose,
                hook_pose=self.hook.pose.raw_pose,
                tcp_pose=self.agent.tcp_pose.raw_pose,
                tcp_to_obj_pos=self.hanger.pose.p - self.agent.tcp_pos,
                hanger_hook_pos=info["hanger_hook_pos"],
                hook_seat_pos=info["hook_seat_pos"],
                hanger_hook_to_seat=(
                    info["hook_seat_pos"] - info["hanger_hook_pos"]
                ),
                hanger_grasp_pos=info["hanger_grasp_pos"],
                tcp_to_grasp_pos=(
                    info["hanger_pregrasp_pos"] - self.agent.tcp_pos
                ),
            )
        return obs

    def compute_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        # PickCube-style Stage 1: approach a real shoulder and form a balanced
        # two-finger grasp.  Approaching alone is intentionally weak; it must
        # not be more profitable than making contact and lifting.
        reaching_reward = 1.0 - torch.tanh(
            8.0 * info["tcp_to_grasp_dist"]
        )
        alignment_gate = torch.clamp(
            (0.12 - info["tcp_to_grasp_dist"]) / 0.08,
            min=0.0,
            max=1.0,
        )
        close_gate = alignment_gate
        close_command = torch.clamp(
            action[:, -1], min=0.0, max=1.0
        )
        open_command = torch.clamp(
            -action[:, -1], min=0.0, max=1.0
        )
        # A thin hanger must be centred between both pads before closing.
        # This is the analogue of PickCube's TCP-to-object distance, augmented
        # with a left/right balance term so one-finger pushing is not rewarded.
        centered_score = (
            1.0
            - torch.tanh(
                12.0 * info["finger_center_to_grasp_dist"]
            )
        ) * (
            1.0
            - torch.tanh(
                35.0 * info["finger_grasp_imbalance"]
            )
        )
        # Exact alignment/centring must improve a close command, not gate it
        # out completely.  V9 multiplied both near-zero scores and therefore
        # gave random closing exploration almost no learning signal.
        close_centering_score = 0.20 + 0.80 * centered_score
        close_alignment_score = (
            0.25 + 0.75 * info["pregrasp_alignment"]
        )
        remaining_close_travel = (
            1.0 - info["gripper_close_progress"]
        )
        pregrasp_close_reward = (
            close_gate
            * close_centering_score
            * close_alignment_score
            * close_command
            * remaining_close_travel
        )
        close_progress_reward = (
            close_gate
            * close_centering_score
            * close_alignment_score
            * info["gripper_close_progress"]
        )

        left_contact_score = info["left_finger_contact_score"]
        right_contact_score = info["right_finger_contact_score"]
        balanced_contact_score = torch.minimum(
            left_contact_score, right_contact_score
        )
        single_contact_score = (
            torch.maximum(left_contact_score, right_contact_score)
            - balanced_contact_score
        )
        reward = (
            0.30 * reaching_reward
            + 0.20
            * alignment_gate
            * info["pregrasp_alignment"]
            + 2.00 * pregrasp_close_reward
            + 0.75 * close_progress_reward
            + 0.25 * single_contact_score
            + 2.00 * balanced_contact_score
        )
        # Before a grasp, negative gripper action only re-opens the fingers.
        # Penalising it near the object gives the actor a direct, signed signal
        # instead of relying on the sparse is_grasped transition.
        reward -= (
            0.50
            * close_gate
            * close_centering_score
            * open_command
            * (1.0 - balanced_contact_score)
        )

        # A fully closed empty gripper is a dead end.  The old distance-based
        # width reward paid this state continuously and produced the observed
        # hover/close shortcut.
        empty_close = torch.relu(
            (info["gripper_close_progress"] - 0.85) / 0.15
        ) * (1.0 - balanced_contact_score)
        reward -= (
            0.75 * close_gate * centered_score * empty_close
        )
        # PickCube-style Stage 2: a true grasp switches to a higher reward
        # layer.  Leaving the table and passing lift milestones are the main
        # objectives; transport and orientation unlock only after lifting.
        lift_progress = torch.clamp(
            info["hanger_lift_height"] / 0.08, min=0.0, max=1.0
        )
        hanger_off_table = (
            (~info["hanger_touching_table"])
            & (info["hanger_lift_height"] > 0.005)
        )
        lift_milestones = (
            (hanger_off_table & (info["hanger_lift_height"] > 0.01)).float()
            + (
                hanger_off_table
                & (info["hanger_lift_height"] > 0.03)
            ).float()
            + (
                hanger_off_table
                & (info["hanger_lift_height"] > 0.06)
            ).float()
        )
        hook_approach = 1.0 - torch.tanh(
            10.0 * info["hook_distance"]
        )
        orientation_reward = (
            info["upright_score"].clamp(min=0.0)
            * info["plane_alignment"]
        )
        transport_gate = (
            hanger_off_table.float() * lift_progress
        )
        grasp_stage_reward = (
            3.5
            + 1.0 * hanger_off_table.float()
            + 2.0 * lift_progress
            + 0.5 * lift_milestones
            + 1.25 * transport_gate * hook_approach
            + 0.50 * transport_gate * orientation_reward
        )
        # A two-sided contact while the hanger is still supported by the
        # table is not a completed grasp.  Without this term, the 3.5-point
        # grasp-stage baseline created a stable "pinch and hold on the table"
        # shortcut, so the policy had little reason to lift.
        grasp_stage_reward -= (
            1.5 * info["hanger_touching_table"].float()
        )
        reward = torch.where(
            info["is_grasped"],
            grasp_stage_reward,
            reward,
        )

        # Stage 3: arbitrary impacts no longer earn contact reward.  Contact
        # counts only when the queried hanger hook is already near the seat.
        valid_hook_contact = (
            info["hook_contact"] & (info["hook_distance"] < 0.05)
        )
        reward += 0.25 * info["inserted_geometry"].float()
        reward += 0.25 * valid_hook_contact.float()

        # Once the hanger is geometrically inserted and supported by the hook,
        # explicitly reward the negative gripper action that begins releasing
        # it.  Waiting for is_grasped to become false made release too sparse.
        release_ready = (
            info["is_grasped"]
            & info["inserted_geometry"]
            & info["hook_contact"]
        )
        reward += (
            0.25 * release_ready.float() * open_command
        )

        # Stage 4: releasing a valid hanging candidate must be worth more than
        # continuing to hold it.  Stability then grows monotonically to 10.
        released_hanging = (
            info["hanging_candidate"] & (~info["is_grasped"])
        )
        release_stage_reward = (
            10.8
            + (self._stable_hang_steps.float() / 10.0)
        )
        reward = torch.where(
            released_hanging,
            torch.maximum(reward, release_stage_reward),
            reward,
        )

        # Once the hanger has been picked up, dropping it back onto the table
        # is undesirable.  Initial tabletop contact is not penalized.
        dropped_after_grasp = (
            self._has_been_grasped
            & info["hanger_touching_table"]
            & (~info["is_grasped"])
        )
        reward -= 3.0 * dropped_after_grasp.float()
        # A flat 10 mm hanger must be pinched near its upper side wall.  Table
        # contact is neither a valid pregrasp nor useful support and was the
        # dominant V8 shortcut before the raised pregrasp target was added.
        reward -= 2.0 * info["gripper_touching_table"].float()
        reward[info["success"]] = 12.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict
    ):
        return self.compute_dense_reward(obs, action, info) / 12.0
