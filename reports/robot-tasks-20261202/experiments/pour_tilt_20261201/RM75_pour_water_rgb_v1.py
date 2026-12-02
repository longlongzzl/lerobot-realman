"""PourWater RGB v1 (2026-10-23): paper architecture task, standard camera/DR, configurable layout.

Derived from RM75_pour_water_v4.py (sha fd91ed46...). Changes, all task-local (no site-packages edits):
  * Camera: base_camera_settings must equal std_camera_dr_v1.json (asserted). Parent RM75PourCup
    _default_sensor_configs is used: dFOV = U(+-camera_fov_noise) = U(+-2 deg) at sensor build.
    Eye offset resampled every control step by the parent (_before_control_step); scale 0.025 through
    make_camera_rectangular_prism gives the ACTUAL U(+-0.0125) m (user decision 2026-10-23).
  * Lighting: standard elevation sampling sin(el)~U(.5,1), dir=[cos el cos az, cos el sin az, -sin el],
    ambient U(.1,.5), directional U(1,4), shadow U(.1,2) (COMMON_RULES sec. 9).
  * Layout: bottle/holder centres, reset half-ranges, optional platform (fixed box, collides, receives
    the table texture randomization), start qpos — all from a layout dict.
  * Object material DR: specular U(0,1), roughness U(.3,.9) for bottle and holder visuals.
  * Heights are support-relative (platform top z0).
  * Reward: potential-based stage shaping + one-shot particle credit + bounded per-step costs,
    incl. a bounded joint-limit margin cost. Fail is not an escape from costs (see reward docstring).
ROI entities: gripper, object (bottle), holder (decision 2026-10-23: 3 segmentation entities only).
Gripper/arm control mode unchanged from V4 (pd_joint_target_delta_pos, task-local anti-windup).
"""
from pathlib import Path
import json, math
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat
from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras.RM75_pour_cup import RM75PourCupEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SimConfig, SceneConfig, GPUMemoryConfig
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

ROOT = Path(__file__).resolve().parent
ENV_ID = 'RM75PourWaterRGB-v1'
STD = json.loads((ROOT / 'std_camera_dr_v1.json').read_text())
V4_START = (0.3838, -0.7976, -0.7662, -2.0775, 0.9014, -2.2260, -2.1529)
DEFAULT_LAYOUT = dict(bottle_center=(.25, .025), bottle_half=(.04, .04), holder_center=(.42, .025),
                      holder_half=(.04, .03), platform=None, start_qpos=V4_START, horizon=300)
GAMMA = .99  # Table VIII; used to size the fail penalty


def pour_tilt_progress(bottle_axis, mouth_from_rim, bottom_above_rim, capture_radius):
    """Angular progress over the cup, faded across one cup radius and 30 mm of clearance."""
    lateral = torch.linalg.vector_norm(mouth_from_rim[..., :2], dim=-1)
    centered = ((2 * capture_radius - lateral) / capture_radius).clamp(0, 1)
    clear = (bottom_above_rim / .030).clamp(0, 1)
    angle = torch.atan2(torch.linalg.vector_norm(bottle_axis[..., :2], dim=-1),
                        bottle_axis[..., 2])
    return centered * clear * (angle / math.radians(150)).clamp(0, 1)


def potential(reach, orientation, stable, lift, move, tilt):
    """Stage potential. Held stages are gated by the CURRENT stable grasp (dropping returns the credit).
    Shaping reward is phi_t - phi_{t-1} (telescoping: oscillation nets ~0, holding still earns 0)."""
    return (1.0 * reach + .3 * reach * orientation + 1.5 * stable + 2.0 * stable * lift
            + 2.5 * stable * lift * move + 2.5 * stable * move * tilt)


def credit_update(credited, valid, moving):
    """One-shot per-ball credit. credited/valid: [n,16] bool, moving: [n] bool (a real control step).
    A ball is counted the first time it is valid on a moving step; leaving and re-entering, or repeated
    evaluate() calls within one step (moving False), never count again. Returns (new_count[n], credited)."""
    new = valid & ~credited & moving[:, None]
    return new.sum(-1), credited | new


def _lighting_sample(rng):
    """Standard light sample (COMMON_RULES sec. 9). Returns direction and scalars."""
    lt = STD['domain_randomization_config']['lighting']
    az = float(rng.uniform(*lt['azimuth']))
    s = float(rng.uniform(math.sin(math.radians(lt['elevation_deg'][0])), math.sin(math.radians(lt['elevation_deg'][1]))))
    el = math.asin(s)
    direction = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)]
    return dict(direction=direction, elevation_deg=math.degrees(math.asin(-direction[2])), azimuth=az,
                ambient=float(rng.uniform(*lt['ambient'])), intensity=float(rng.uniform(*lt['directional_intensity'])),
                shadow=float(rng.uniform(*lt['shadow'])))


@register_env(ENV_ID, max_episode_steps=300)
class RM75PourWaterRGBEnv(RM75PourCupEnv):
    ball_count = 16
    ball_radius = .004
    success_ball_count = 15
    success_hold_steps = 10
    holder_height = .119015
    holder_capture_radius = .032

    def __init__(self, *args, layout=None, **kwargs):
        for key in ('reset_state_path_anywhere', 'reset_state_path_near_grasp', 'reset_state_path_grasped',
                    'reset_state_path_near_goal', 'reset_state_ratio', 'reset_state_seed'):
            kwargs.pop(key, None)
        cam = kwargs.get('base_camera_settings')
        std = STD['base_camera_settings']
        assert cam is not None, 'base_camera_settings required'
        # The parent env converts pos/target to float32 CUDA tensors IN PLACE; PPO passes one env_kwargs dict to
        # both eval and train envs, so hand the parent a private copy and compare at float32 precision.
        tol = lambda v: [float(x) for x in (v.tolist() if hasattr(v, 'tolist') else v)]
        cam = {k: (tol(v) if k in ('pos', 'target') else v) for k, v in cam.items()}
        kwargs['base_camera_settings'] = cam
        assert all(abs(x - float(y)) < 1e-6 for x, y in zip(cam['pos'], std['pos'])), cam
        assert all(abs(x - float(y)) < 1e-6 for x, y in zip(cam['target'], std['target'])), cam
        assert abs(float(cam['fov']) - float(std['fov'])) < 1e-6, cam
        dr = dict(kwargs.get('domain_randomization_config') or {})
        sdr = STD['domain_randomization_config']
        dr.update(max_camera_offset=tuple(sdr['max_camera_offset']), camera_view_rot_noise=float(sdr['camera_view_rot_noise']),
                  camera_target_noise=float(sdr['camera_target_noise']), camera_fov_noise=float(sdr['camera_fov_noise']),
                  randomize_lighting=bool(sdr['randomize_lighting']))
        kwargs['domain_randomization_config'] = dr
        L = dict(DEFAULT_LAYOUT); L.update(layout or {})
        self.layout = L
        self.bottle_center, self.bottle_half_range = tuple(L['bottle_center']), tuple(L['bottle_half'])
        self.holder_center, self.holder_half_range = tuple(L['holder_center']), tuple(L['holder_half'])
        self.support_z = float(L['platform']['top_height']) if L.get('platform') else 0.
        super().__init__(*args, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(sim_freq=240, control_freq=20,
            scene_config=SceneConfig(contact_offset=.001, rest_offset=0, solver_position_iterations=16, solver_velocity_iterations=4),
            gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2**22, max_rigid_patch_count=2**21))

    def _load_lighting(self, options):
        if self.domain_randomization and self.domain_randomization_config.randomize_lighting:
            s = _lighting_sample(self._batched_episode_rng[0])
        else:
            s = dict(direction=[0., 0.5, -0.866], elevation_deg=60., azimuth=math.pi / 2, ambient=.3, intensity=2., shadow=1.)
        self.light_sample = s
        self.scene.set_ambient_light([s['ambient']] * 3)
        self.scene.add_directional_light(s['direction'], [s['intensity']] * 3, shadow=True,
                                         shadow_scale=s['shadow'], shadow_map_size=128)

    @property
    def _default_human_render_camera_configs(self):
        return CameraConfig('render_camera', sapien_utils.look_at(STD['base_camera_settings']['pos'], [.2, .05, .05]),
                            384, 384, 1.05, .01, 100)

    def _material(self, rng, base):
        random = self.domain_randomization
        spec = float(rng.uniform(*STD['domain_randomization_config']['material']['specular'])) if random else .2
        rough = float(rng.uniform(*STD['domain_randomization_config']['material']['roughness'])) if random else .6
        return sapien.render.RenderMaterial(base_color=base, roughness=rough, specular=spec)

    def _load_scene(self, options):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.rest_qpos = torch.tensor(tuple(self.layout['start_qpos']) + (0.,) * 6, device=self.device)
        self.table_pose = Pose.create_from_pq(p=[.617, .1, -.9196429], q=euler2quat(0, 0, np.pi / 2))
        z0 = self.support_z
        bottles, holders, plats = [], [], []
        self.build_randomization = []
        P = self.layout.get('platform')
        for i in range(self.num_envs):
            rng = self._batched_episode_rng[i]
            random = self.domain_randomization
            mass = float(rng.uniform(.12, .18)) if random else .15
            friction = float(rng.uniform(.65, 1.0)) if random else .8
            if self.BOTTLE_FRICTION_OVERRIDE is not None:  # diagnostics only (physics replay); never set in training
                friction = float(self.BOTTLE_FRICTION_OVERRIDE)
            mat = sapien.physx.PhysxMaterial(friction, friction, 0)
            b = self.scene.create_actor_builder(); b.set_scene_idxs([i])
            b.initial_pose = sapien.Pose([.25, .025, z0 + .001])
            b.add_box_collision(half_size=[.0275, .025, .0015], pose=sapien.Pose([0, 0, .0015]), material=mat)
            for path in sorted((ROOT / 'assets/bottle_collision').glob('*.obj')):
                b.add_convex_collision_from_file(str(path), material=mat)
            white = float(rng.uniform(.80, .96)) if random else .93
            b.add_visual_from_file(str(ROOT / 'assets/bottle_open_visual.obj'), scale=[.001] * 3,
                                   material=self._material(rng, [white, white, white * .97, 1]))
            b.set_mass_and_inertia(mass, sapien.Pose([0, 0, .068]), [mass * .00185, mass * .00187, mass * .00046])
            bottle = b.build(name='pour_bottle_%d' % i)
            self.remove_from_state_dict_registry(bottle); bottles.append(bottle)
            b = self.scene.create_actor_builder(); b.set_scene_idxs([i])
            b.initial_pose = sapien.Pose([.30, .205, z0 + .001])
            hp = sapien.Pose([0, 0, .05951224], euler2quat(np.pi / 2, 0, 0))
            hm = sapien.physx.PhysxMaterial(.8, .8, 0)
            b.add_multiple_convex_collisions_from_file(str(ROOT / 'assets/holder.glb.coacd.ply'),
                scale=[.121001, .118932, .131089], pose=hp, material=hm)
            # GLB embedded texture kept (V5 fix); material scalars randomized below after build.
            b.add_visual_from_file(str(ROOT / 'assets/holder.glb'), scale=[.121001, .118932, .131089], pose=hp)
            holder_mass = float(rng.uniform(.18, .25)) if random else .22
            b.set_mass_and_inertia(holder_mass, sapien.Pose([0, 0, .052]), [holder_mass * .0016] * 2 + [holder_mass * .0013])
            holder = b.build(name='pour_holder_%d' % i)
            self.remove_from_state_dict_registry(holder); holders.append(holder)
            if P:
                b = self.scene.create_actor_builder(); b.set_scene_idxs([i])
                sx, sy = P['size_xy']
                b.initial_pose = sapien.Pose([P['centre_xy'][0], P['centre_xy'][1], z0 / 2])
                pm = sapien.physx.PhysxMaterial(.6, .6, 0)
                b.add_box_collision(half_size=[sx / 2, sy / 2, z0 / 2], material=pm)
                b.add_box_visual(half_size=[sx / 2, sy / 2, z0 / 2], material=self._material(rng, [.8, .7, .55, 1]))
                plats.append(b.build_static(name='pour_platform_%d' % i))
            self.build_randomization.append(dict(bottle_mass_kg=mass, bottle_friction=friction, holder_mass_kg=holder_mass))
        self.bottle = Actor.merge(bottles, name='bottle'); self.add_to_state_dict_registry(self.bottle)
        self.holder = Actor.merge(holders, name='holder'); self.add_to_state_dict_registry(self.holder)
        self.platform = Actor.merge(plats, name='platform') if plats else None
        if self.domain_randomization:  # holder visual material scalars (texture kept)
            for i, h in enumerate(holders):
                rng = self._batched_episode_rng[i]
                spec = float(rng.uniform(*STD['domain_randomization_config']['material']['specular']))
                rough = float(rng.uniform(*STD['domain_randomization_config']['material']['roughness']))
                comp = h._objs[0].find_component_by_type(sapien.render.RenderBodyComponent) if hasattr(h, '_objs') else None
                if comp is not None:
                    for shape in comp.render_shapes:
                        for part in shape.parts:
                            part.material.specular = spec; part.material.roughness = rough
        self.balls = []
        ball_mat = sapien.physx.PhysxMaterial(.05, .04, 0)
        for k in range(self.ball_count):
            b = self.scene.create_actor_builder(); b.initial_pose = sapien.Pose([.25, .025, z0 + .012 + k * .009])
            b.add_sphere_collision(radius=self.ball_radius, material=ball_mat, density=1000)
            b.add_sphere_visual(radius=self.ball_radius, material=sapien.render.RenderMaterial(base_color=[.06, .40, .92, 1], roughness=.35))
            self.balls.append(b.build(name='water_%02d' % k))
        fg = [self.agent.robot, self.table_scene.table, self.bottle, self.holder] + self.balls
        if self.platform is not None:
            fg.append(self.platform)
        for a in fg:
            self.remove_object_from_greenscreen(a)
        tables = [self.agent.robot, self.table_scene.table] + ([self.platform] if self.platform is not None else [])
        for a in tables:
            self.remove_object_from_greenscreen_table(a)
        if self.GRIPPER_FRICTION is not None:  # user's mu5 change (V4 grip_friction_config), contact links only
            # Same scope as the user's grip_friction_config.apply(mu=5): Support_Link shapes only (pads have no
            # collision shape in RM75-B.urdf). patch_radius .1 stays from the agent urdf_config. One private
            # material per shape, kept alive on the env (the user's lineage found freed materials revert).
            mu = float(self.GRIPPER_FRICTION); changed = 0; self._grip_materials = []
            for ln in self.agent.robot.links:
                if ln.name in ('gripper_Left_Support_Link', 'gripper_Right_Support_Link'):
                    for obj in ln._objs:
                        for s in obj.get_collision_shapes():
                            m = sapien.physx.PhysxMaterial(mu, mu, s.physical_material.restitution)
                            self._grip_materials.append(m); s.set_physical_material(m); changed += 1
            assert changed >= 2 * self.num_envs, changed
            self.gripper_friction_report = dict(mu=mu, shapes_changed=changed)
        gripper = [l for l in self.agent.robot.links if l.name.split('-')[0].startswith('gripper_') and 'pad' not in l.name.lower()]
        self.register_roi_links('gripper', gripper)
        self.register_roi('object', self.bottle); self.register_roi('holder', self.holder)
        b = self.scene.create_actor_builder(); b.initial_pose = sapien.Pose()
        self.camera_mount = b.build_kinematic('camera_mount')
        n = self.num_envs
        z = lambda dt=torch.float32: torch.zeros(n, device=self.device, dtype=dt)
        self._hold, self._grasp_dwell = z(torch.long), z(torch.long)
        self._lifted_once, self._grasped_once = z(torch.bool), z(torch.bool)
        self._credited = torch.zeros((n, self.ball_count), device=self.device, dtype=torch.bool)
        self._phi_prev = z(); self._phi_init = z(torch.bool)
        self._last_update = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self._holder_initial = torch.zeros((n, 3), device=self.device)
        self._shaping = z(); self._capture_bonus = z(); self._spill_new = z(); self._down_count = z(torch.long)
        self._spill_credited = torch.zeros((n, self.ball_count), device=self.device, dtype=torch.bool)

    def _after_reconfigure(self, options):
        super()._after_reconfigure(options)
        # Platform gets the same texture distribution as the table (independent draw per env).
        if self.platform is not None and getattr(self, 'use_table_texture_randomization', False) and len(getattr(self, '_table_textures', [])):
            idx = self._batched_main_rng.choice(len(self._table_textures), size=(self.num_envs,), replace=True)
            idx = np.asarray(idx).flatten()
            for i, obj in enumerate(self.platform._objs):
                comp = obj.find_component_by_type(sapien.render.RenderBodyComponent)
                if comp is None:
                    continue
                for shape in comp.render_shapes:
                    for part in shape.parts:
                        part.material.set_base_color_texture(sapien.render.RenderTexture2D(self._table_textures[int(idx[i])]))
                        part.material.set_base_color([1., 1., 1., 1.])

    def _initialize_episode(self, env_idx, options):
        n = len(env_idx); dev = self.device; z0 = self.support_z
        self.table_scene.initialize(env_idx)
        self.table_scene.table.set_pose(self.table_pose)
        q = self.rest_qpos.repeat(n, 1)
        if self.domain_randomization:
            q[:, :7] += torch.randn((n, 7), device=dev) * .02
        limits = self.agent.robot.get_qlimits()[env_idx, :7]
        q[:, :7] = q[:, :7].clamp(limits[..., 0] + .005, limits[..., 1] - .005)
        self.agent.robot.set_qpos(q); self.agent.robot.set_qvel(torch.zeros_like(q))
        # Base yaw 90 deg (COMMON_RULES sec. 7): parent loads at 120 deg; reset it here.
        self.agent.robot.set_pose(Pose.create_from_pq(p=[0, 0, 0], q=euler2quat(0, 0, np.pi / 2), device=dev))
        self.camera_mount.set_pose(self.sample_camera_poses(n))

        def sample(center, half, yaw_max):
            p = torch.zeros((n, 3), device=dev); p[:, :2] = torch.tensor(center, device=dev)
            yaw = torch.zeros(n, device=dev)
            if self.domain_randomization:
                p[:, :2] += (torch.rand((n, 2), device=dev) * 2 - 1) * torch.tensor(half, device=dev)
                yaw = (torch.rand(n, device=dev) * 2 - 1) * yaw_max
            p[:, 2] = z0 + .0006
            qq = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
            return p, qq
        bp, bq = sample(self.bottle_center, self.bottle_half_range, np.pi / 12)
        hp, hq = sample(self.holder_center, self.holder_half_range, np.pi)
        self.bottle.set_pose(Pose.create_from_pq(bp, bq)); self.holder.set_pose(Pose.create_from_pq(hp, hq))
        self._holder_initial[env_idx] = hp
        rot = quaternion_to_matrix(bq); zero = torch.zeros((n, 3), device=dev)
        for k, a in enumerate(self.balls):
            offset = torch.tensor([((k % 4) - 1.5) * .010, ((k // 4) % 2 - .5) * .011, .012 + (k // 8) * .012], device=dev)
            local = offset.repeat(n, 1)
            if self.domain_randomization:
                local += (torch.rand_like(local) * 2 - 1) * .0004
            a.set_pose(Pose.create_from_pq(bp + torch.bmm(rot, local.unsqueeze(-1)).squeeze(-1)))
            a.set_linear_velocity(zero); a.set_angular_velocity(zero)
        for a in (self.bottle, self.holder):
            a.set_linear_velocity(zero); a.set_angular_velocity(zero)
        for buf in (self._hold, self._grasp_dwell, self._lifted_once, self._grasped_once, self._credited,
                    self._phi_prev, self._phi_init, self._shaping, self._capture_bonus, self._spill_new, self._spill_credited,
                    self._down_count):
            buf[env_idx] = 0
        self._last_update[env_idx] = -1

    def step(self, action):
        # Task-local anti-windup (unchanged from V4): targets stay inside limits and within .20 rad of qpos.
        # Skip for pd_joint_pos (absolute targets) — only applies to delta-mode training.
        if isinstance(action, torch.Tensor):
            arm = self.agent.controller.controllers['arm']
            if arm._target_qpos is not None and getattr(arm.config, 'use_delta', False):
                limits = self.agent.robot.get_qlimits()[:, :7]
                lo = torch.maximum(limits[..., 0] + .005, arm.qpos - .20)
                hi = torch.minimum(limits[..., 1] - .005, arm.qpos + .20)
                arm._target_qpos = arm._target_qpos.clamp(lo, hi)
                action = action.clone().clamp(-1, 1)
                target = (arm._target_qpos + .05 * action[:, :7]).clamp(lo, hi)
                action[:, :7] = (target - arm._target_qpos) / .05
        return super().step(action)

    def _get_obs_extra(self, info):
        # Actor: measured joints/controller state + RGB only (no privileged object state).
        return dict(dist_to_rest_qpos=self.agent.robot.qpos[:, :7] - self.rest_qpos[:7])

    def _get_obs_sensor_data(self, apply_texture_transforms=True):
        obs = super()._get_obs_sensor_data(apply_texture_transforms)
        for data in obs.values():
            if not isinstance(data, dict) or 'segmentation' not in data:
                continue
            seg = data['segmentation'][..., 0]; h, w = seg.shape[-2:]
            boxes = {}; union = torch.zeros_like(seg, dtype=torch.bool)
            for name, actors in self._roi_registry.items():
                ids = torch.unique(torch.cat([a.per_scene_id for a in actors])).to(seg.device)
                mask = torch.isin(seg, ids); union |= mask
                box = self._mask_to_bbox(mask.float()).clamp(min=0)
                box[:, 0] = (box[:, 0] - 3).clamp(0, h); box[:, 1] = (box[:, 1] - 3).clamp(0, w)
                box[:, 2] = (box[:, 2] + 3).clamp(0, h); box[:, 3] = (box[:, 3] + 3).clamp(0, w)
                boxes[name] = box
            data['roi_bboxes'] = boxes
            if 'org_rgb' not in data:
                data['org_rgb'] = data['rgb'].clone()
            if 'mask' not in data:
                data['mask'] = union.unsqueeze(-1).float()
        return obs

    def _water_state(self):
        z0 = self.support_z
        p = torch.stack([a.pose.p for a in self.balls], 1)
        v = torch.stack([a.linear_velocity for a in self.balls], 1)
        hr = quaternion_to_matrix(self.holder.pose.q)
        local = torch.bmm(p - self.holder.pose.p[:, None, :], hr)
        radial = torch.linalg.vector_norm(local[:, :, :2], dim=-1)
        inside = (radial < self.holder_capture_radius) & (local[:, :, 2] > .006) & (local[:, :, 2] < self.holder_height - .008)
        settled = inside & (torch.linalg.vector_norm(v, dim=-1) < .08)
        br = quaternion_to_matrix(self.bottle.pose.q)
        bl = torch.bmm(p - self.bottle.pose.p[:, None, :], br)
        in_bottle = (bl[:, :, 0].abs() < .025) & (bl[:, :, 1].abs() < .023) & (bl[:, :, 2] > .002) & (bl[:, :, 2] < .15)
        spilled = (~inside) & (~in_bottle) & (p[:, :, 2] < z0 + .014)
        return p, v, inside, settled, spilled, hr, br

    def _joint_margin(self):
        q = self.agent.robot.qpos[:, :7]
        lim = self.agent.robot.get_qlimits()[:, :7]
        return torch.minimum(q - lim[..., 0], lim[..., 1] - q)

    def evaluate(self):
        p, v, inside, settled, spilled, hr, br = self._water_state()
        z0 = self.support_z
        grasp_target = self.bottle.pose.p + br[:, :, 2] * .09
        pad_l, pad_r = self.agent.finger1_pad.pose.p, self.agent.finger2_pad.pose.p
        dist = torch.linalg.vector_norm((pad_l + pad_r) * .5 - grasp_target, dim=-1)
        left = self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.bottle)
        right = self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.bottle)
        lf, rf = torch.linalg.vector_norm(left, dim=-1), torch.linalg.vector_norm(right, dim=-1)
        axis = pad_r - pad_l; gap = torch.linalg.vector_norm(axis, dim=-1); axis = axis / (gap[:, None] + 1e-8)
        between = ((grasp_target - pad_l) * axis).sum(-1)
        opposed = ((left * axis).sum(-1) * (right * axis).sum(-1) < 0)
        grasp = (lf > .2) & (rf > .2) & opposed & (between > 0) & (between < gap) & (dist < .07) & (gap < .085)
        clearance = (self.bottle.pose.p[:, 2] + .145 * br[:, 2, 2].clamp(max=0) - .0275 * br[:, 2, 0].abs() - .025 * br[:, 2, 1].abs()) - z0
        lift = ((clearance - .003) / .08).clamp(0, 1)
        mouth = self.bottle.pose.p + br[:, :, 2] * .145
        vertical_projection = (br * hr[:, :, 2, None]).sum(1)
        drop = .145 * vertical_projection[:, 2].clamp(min=0) + .0275 * vertical_projection[:, 0].abs() + .025 * vertical_projection[:, 1].abs()
        goal_height = (self.holder_height + .04 + drop).clamp(min=.19)
        goal = self.holder.pose.p + hr[:, :, 2] * goal_height[:, None]
        mouth_dist = torch.linalg.vector_norm(mouth - goal, dim=-1)
        tcp_axis = quaternion_to_matrix(self.agent.tcp_pose.q)[:, :, 2]
        side_alignment = (1 - (tcp_axis * br[:, :, 2]).sum(-1).abs()).clamp(0, 1)
        jaw_alignment = (1 - (axis * br[:, :, 2]).sum(-1).abs()).clamp(0, 1)
        orientation = side_alignment * jaw_alignment
        closed = ((.101 - gap) / .035).clamp(0, 1)
        fresh = self._elapsed_steps != self._last_update
        moving_step = fresh & (self._elapsed_steps > 0)
        self._grasp_dwell = torch.where(moving_step, torch.where(grasp, self._grasp_dwell + 1, torch.zeros_like(self._grasp_dwell)), self._grasp_dwell)
        stable_grasp = (self._grasp_dwell >= 3) & grasp
        rim = self.holder.pose.p + hr[:, :, 2] * self.holder_height
        bottom_above_rim = z0 + clearance - rim[:, 2]
        tilt = pour_tilt_progress(br[:, :, 2], mouth - rim, bottom_above_rim,
                                  self.holder_capture_radius)
        holder_shift = torch.linalg.vector_norm(self.holder.pose.p - self._holder_initial, dim=-1)
        holder_stable = (hr[:, 2, 2] > .96) & (holder_shift < .025) & (torch.linalg.vector_norm(self.holder.linear_velocity, dim=-1) < .05)
        self._grasped_once |= moving_step & grasp
        self._lifted_once |= moving_step & stable_grasp & (clearance > .03)
        capture_valid = settled & holder_stable[:, None] & self._lifted_once[:, None]
        candidate = (capture_valid.sum(-1) >= self.success_ball_count) & (spilled.sum(-1) <= 1)
        self._hold = torch.where(moving_step, torch.where(candidate, self._hold + 1, 0), self._hold)
        # Hard failures always terminate: holder tipped, holder pushed > 7 cm, bottle fallen below the support
        # (off the table/platform edge). A bottle dropped ON the support is NOT a failure (regrasp allowed).
        # Spilling > 3 balls terminates only in the SPILL_TERMINAL variant; otherwise it is a one-shot cost.
        # Bottle down: not grasped and tipped past 60 deg for 5 consecutive control steps (dropped / knocked over).
        down = (~grasp) & (br[:, 2, 2] < .5)
        self._down_count = torch.where(moving_step, torch.where(down, self._down_count + 1, torch.zeros_like(self._down_count)), self._down_count)
        bottle_down = self._down_count >= 5
        fail_hard = (hr[:, 2, 2] < .7) | (holder_shift > .07) | (self.bottle.pose.p[:, 2] < z0 - .04) | bottle_down
        fail = fail_hard | ((spilled.sum(-1) > 3) & bool(self.SPILL_TERMINAL))
        # Potential (stage shaping). Every held stage is gated by the CURRENT stable grasp, so dropping
        # the bottle returns the held credit (negative shaping), and repeating a stage cannot be farmed.
        stable_f = stable_grasp.float()
        move = 1 - torch.tanh(6 * mouth_dist)
        reach = 1 - torch.tanh(5 * dist)
        phi = potential(reach, orientation, stable_f, lift, move, tilt)
        prev = torch.where(self._phi_init, self._phi_prev, phi)
        self._shaping = torch.where(fresh, torch.where(moving_step, phi - prev, torch.zeros_like(phi)), self._shaping)
        new_cap, self._credited = credit_update(self._credited, capture_valid, moving_step)
        self._capture_bonus = torch.where(fresh, new_cap.float() * self.W_CAPTURE, self._capture_bonus)
        new_spill, self._spill_credited = credit_update(self._spill_credited, spilled, moving_step)
        self._spill_new = torch.where(fresh, new_spill.float(), self._spill_new)
        self._phi_prev = torch.where(fresh, phi, self._phi_prev)
        self._phi_init |= fresh
        self._last_update = self._elapsed_steps.clone()
        margin = self._joint_margin()
        success = (self._hold >= self.success_hold_steps) & ~fail
        return dict(success=success, fail=fail, is_grasped=grasp, grasped_once=self._grasped_once.clone(),
            lifted_once=self._lifted_once.clone(), balls_in_holder=inside.sum(-1).float(), balls_settled=settled.sum(-1).float(),
            balls_spilled=spilled.sum(-1).float(), capture_fraction=inside.float().mean(-1), hold_steps=self._hold.float(),
            holder_stable=holder_stable, holder_shift=holder_shift, tcp_to_bottle_dist=dist, bottle_lift=lift,
            bottle_clearance=clearance, grasp_gap=gap, mouth_to_holder_dist=mouth_dist, bottle_tilt=br[:, 2, 2],
            normal_force_left=lf, normal_force_right=rf, close_misalignment=(1 - torch.exp(-torch.square(dist / .06)) * orientation.square()) * closed * (~grasp),
            stable_grasp=stable_grasp, grasp_center_dist=dist, side_alignment=orientation, gripper_closed=closed,
            low_finger=(torch.minimum(pad_l[:, 2], pad_r[:, 2]) < z0 + .012), phi=phi, shaping=self._shaping.clone(),
            phi_prev_for_fail=prev, capture_bonus=self._capture_bonus.clone(), joint_margin=margin,
            joint_margin_min=margin.amin(-1), tilt_progress=tilt, move_progress=move, reach_progress=reach,
            bottle_pose=self.bottle.pose.raw_pose, holder_pose=self.holder.pose.raw_pose, tcp_pose=self.agent.tcp_pose.raw_pose,
            credited_balls=self._credited.clone(), grasp_dwell=self._grasp_dwell.clamp(max=3).clone(),
            spill_new=self._spill_new.clone(), fail_hard=fail_hard, bottle_down=bottle_down,
            ball_positions=p, ball_velocities=v)

    def get_info(self):
        return dict(elapsed_steps=self._elapsed_steps.clone(), **self.evaluate())

    # Reward constants (unit-tested in test_reward_rgb_v1.py with gamma = GAMMA).
    W_LIMIT, LIMIT_BAND = .02, .15     # joint-margin cost: W_LIMIT * max_j clamp((band - m_j)/band, 0, 1)
    W_LOW, W_EFFORT, W_MISALIGN = .02, .005, .006
    SUCCESS_REWARD = 20.
    W_CAPTURE = .5          # one-shot per ball settled in the holder
    BOTTLE_FRICTION_OVERRIDE = None  # diagnostics only: fixed bottle material friction instead of DR U(.65, 1.0)
    GRIPPER_FRICTION = None  # None = agent urdf_config (Support_Link mu 2.0); 5.0 = user's mu5 change
    # Spill handling variant (selected after test_reward_rgb_v1.py; see REPORT):
    SPILL_TERMINAL = True   # True: > 3 spilled balls terminates as a failure
    W_SPILL_BALL = 0.       # one-shot cost per newly spilled ball (used when SPILL_TERMINAL is False)
    FAIL_MARGIN = .5        # extra margin of the fail penalty above the escape bound
    # Decision 2026-10-23 (main, REPORT stage 8): default Vc = False. A failure does NOT return the accumulated
    # stage potential; it only pays -fail_penalty(). Deviates from the "phi=0 at terminal" convention (not
    # strictly policy-invariant) but is the only variant passing all ordering/exploration checks.
    # True = V0 control (failure also pays -phi_prev).
    FAIL_RETURNS_PHI = False

    @classmethod
    def max_step_cost(cls):
        return cls.W_LIMIT + cls.W_LOW + cls.W_EFFORT + cls.W_MISALIGN

    @classmethod
    def max_one_shot_penalty(cls):
        return cls.W_SPILL_BALL * cls.ball_count

    @classmethod
    def escape_bound(cls):
        """Most a policy could avoid by terminating: worst per-step cost forever + all remaining one-shot costs."""
        return cls.max_step_cost() / (1 - GAMMA) + cls.max_one_shot_penalty()

    @classmethod
    def fail_penalty(cls):
        # Strictly above the escape bound, computed from the constants, so failing is never a cheaper exit
        # than enduring the bounded costs (COMMON_RULES sec. 2.8).
        return cls.escape_bound() + cls.FAIL_MARGIN

    def reward_terms(self, info, action):
        limit = self.W_LIMIT * ((self.LIMIT_BAND - info['joint_margin']) / self.LIMIT_BAND).clamp(0, 1).amax(-1)
        low = self.W_LOW * info['low_finger'].float()
        effort = torch.zeros_like(limit) if action is None else self.W_EFFORT * action[:, :7].square().mean(-1).clamp(0, 1)
        mis = self.W_MISALIGN * info['close_misalignment']
        spill = self.W_SPILL_BALL * info['spill_new']
        return dict(shaping=info['shaping'], capture=info['capture_bonus'], spill=-spill, limit=-limit, low=-low,
                    effort=-effort, misalign=-mis)

    def compute_dense_reward(self, obs, action, info):
        t = self.reward_terms(info, action)
        reward = sum(t.values())
        reward = torch.where(info['success'], torch.full_like(reward, self.SUCCESS_REWARD), reward)
        fail_r = -torch.full_like(reward, self.fail_penalty())
        if self.FAIL_RETURNS_PHI:
            fail_r = fail_r - info['phi_prev_for_fail']
        return torch.where(info['fail'], fail_r, reward)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 4.


def private_info(env_id, info):
    """Critic-only privileged state (same fields as V4, plus joint margin and potential)."""
    if env_id != ENV_ID:
        raise ValueError(env_id)
    return torch.cat([info['tcp_pose'], info['bottle_pose'], info['holder_pose'],
        info['ball_positions'].flatten(1), info['ball_velocities'].flatten(1),
        torch.stack([info[k].float() for k in ('is_grasped', 'lifted_once', 'balls_settled', 'balls_spilled', 'hold_steps', 'grasp_dwell', 'phi')], -1),
        info['joint_margin'], info['credited_balls'].float()], -1)


def greenscreen_keep(u, min_ratio=.99, min_envs=4):
    """COMMON_RULES sec. 10: fraction of each entity's rendered pixels whose segmentation id is in the
    compositor's keep list (_segmentation_ids_to_keep, used by base_env._green_sceen_rgb). Measured on the
    current (reset) frame over all envs. Pixels outside the keep list are overwritten by the background."""
    obs = u.get_obs()
    seg = obs['sensor_data']['base_camera']['segmentation'][..., 0].long()
    keep = getattr(u, '_segmentation_ids_to_keep', None)
    ents = dict(robot=[l.per_scene_id for l in u.agent.robot.links],
                gripper=[x.per_scene_id for x in u._roi_registry['gripper']],
                bottle=[u.bottle.per_scene_id], holder=[u.holder.per_scene_id])
    if getattr(u, 'platform', None) is not None:
        ents['platform'] = [u.platform.per_scene_id]
    out = dict(overlay_mode=getattr(u, 'rgb_overlay_mode', None), envs=int(seg.shape[0]),
               keep_list_present=keep is not None, entities={})
    ok = seg.shape[0] >= min_envs and keep is not None
    for name, ids in ents.items():
        ids = torch.unique(torch.cat(ids)).to(seg.device)
        mask = torch.isin(seg, ids)
        px = int(mask.sum())
        kept = int((mask & torch.isin(seg, keep.to(seg.device))).sum()) if keep is not None else 0
        ratio = kept / px if px else None
        out['entities'][name] = dict(px=px, px_kept=kept, ratio=ratio)
        ok &= px > 0 and ratio is not None and ratio >= min_ratio
    out['ok'] = bool(ok)
    return out


def manifest(env, n_light=64, n_cam_frames=256):
    """DR manifest checked against std_camera_dr_v1.json (camera offset and light elevation measured)."""
    u = env.unwrapped
    dev = u.device
    nominal = torch.tensor(STD['base_camera_settings']['pos'], device=dev)
    offs = []
    for _ in range(max(1, n_cam_frames // u.num_envs)):
        offs.append(u.sample_camera_poses(u.num_envs).p - nominal)
    offs = torch.cat(offs)
    rng = np.random.default_rng(0)
    lights = [_lighting_sample(rng) for _ in range(n_light)]
    el = [l['elevation_deg'] for l in lights]
    cam = u._sensors['base_camera']
    bounds = STD['domain_randomization_config']['camera_offset_measured_bounds_required']
    m = dict(env_id=ENV_ID, std_sha256=__import__('hashlib').sha256((ROOT / 'std_camera_dr_v1.json').read_bytes()).hexdigest(),
             camera=dict(pos=STD['base_camera_settings']['pos'], target=STD['base_camera_settings']['target'],
                         fov_nominal=STD['base_camera_settings']['fov'],
                         # Parent samples dFOV with the batched rng -> one value per env (array).
                         fov_actual=np.atleast_1d(np.asarray(cam.config.fov, dtype=np.float64)).tolist(),
                         fov_noise=float(u.domain_randomization_config.camera_fov_noise)),
             camera_offset_measured=dict(frames=int(len(offs)), min=offs.amin(0).tolist(), max=offs.amax(0).tolist()),
             light_actual=u.light_sample, light_samples_elevation_deg=dict(n=n_light, min=min(el), max=max(el)),
             table_textures=len(getattr(u, '_table_textures', [])), background_images=len(getattr(u, '_background_images', []) or []),
             layout=u.layout, support_z=u.support_z, platform=u.layout.get('platform'),
             aug_branches=None)
    try:
        aug = u.aug.aug if u.aug is not None else None
        m['aug_branches'] = None if aug is None else [type(x).__name__ for x in aug.children()]
    except Exception as e:  # report, don't hide
        m['aug_branches'] = repr(e)
    m['greenscreen_keep'] = greenscreen_keep(u)
    tol = .0005
    m['checks'] = dict(
        greenscreen_keep=m['greenscreen_keep']['ok'],
        camera_offset=all(-bounds[1] - tol <= x for x in m['camera_offset_measured']['min']) and all(x <= bounds[1] + tol for x in m['camera_offset_measured']['max'])
                      and all(x < -bounds[1] * .9 for x in m['camera_offset_measured']['min']) and all(x > bounds[1] * .9 for x in m['camera_offset_measured']['max']),
        light_elevation=29.999 <= min(el) and max(el) <= 90.001,
        fov_within=max(abs(f - m['camera']['fov_nominal']) for f in m['camera']['fov_actual']) <= float(STD['domain_randomization_config']['camera_fov_noise']) + 1e-6,
        fov_noise=abs(m['camera']['fov_noise'] - float(STD['domain_randomization_config']['camera_fov_noise'])) < 1e-9,
        textures=m['table_textures'] == STD['table_texture_dir']['expected_count'])
    return m
