"""RM75 remote control docking on the verified StackCube visual pipeline."""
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


from home_layout import DOCK_XY, DOCK_YAW, sample_source
from home_dense import task_reward
from side_grip import side_grip_quality
from print_material import dock_colors, dock_scales
from phase_readback import note
ENV_ID = 'RM75RemoteDockWhite-v6'
HORIZON = 300
SOURCE_XY = (0.255, -0.048)
RECEIVER_XY = (0.255, 0.105)
ASSETS = Path(__file__).resolve().parent / 'assets'
from dock_reward import DockProgress
GEOMETRY = {'remote': {'mass_kg': 0.083, 'com_m': [0, 0, 0], 'inertia_kg_m2': [1.7623666666666672e-05, 0.0001371436666666667, 0.00014392200000000005]}, 'dock': {}}
ROIS = ('gripper', 'remote', 'dock')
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
class RemoteDockEnv(RM75StackCubeEnv):
    def __init__(self, *, background_images_dir, table_texture_dir, greenscreen_overlay_path, **kwargs):
        self.light_samples = []
        self.background_paths_last = []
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

    def _draw(self, low, high, size=None):
        if size is None:
            return np.asarray(self._batched_episode_rng.uniform(low, high), dtype=np.float32)
        return np.asarray(self._batched_episode_rng.uniform(low, high, size=size), dtype=np.float32)

    def _build_prop(self, name, *, kinematic):
        scale_draw=self._draw(0.,1.).reshape(self.num_envs)
        if name=='remote':
            signs=np.clip(self.pair_scale*(.98+.04*scale_draw),.90,1.10)
            self._remote_scales=signs
        else:
            signs=dock_scales(self._remote_scales,scale_draw)
        frictions = self._draw(0.3, 0.9).reshape(self.num_envs)
        density_scale = self._draw(0.80, 1.20).reshape(self.num_envs)
        rough = self._draw(0.3, 0.9).reshape(self.num_envs)
        specular = self._draw(0., 1.).reshape(self.num_envs)
        if name == 'dock':
            rough = .32 + (rough - .30) * (.50 / .60)
            specular = .20 + .55 * specular
        color_draw=self._draw(0.,1.,size=(4,))
        colors=dock_colors(color_draw) if name=='dock' else COLOR_LOW+color_draw*(COLOR_HIGH-COLOR_LOW)
        spec = GEOMETRY[name]
        hulls = sorted((ASSETS / name).glob('*.obj'))
        assert len(hulls) == (19 if name=="remote" else 14), name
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
            if name == 'remote':
                button = sapien.render.RenderMaterial(base_color=np.r_[1.-.62*colors[i,:3],1.],
                    roughness=float(rough[i]),specular=float(specular[i]),metallic=0.)
                builder.add_visual_from_file(str(ASSETS/'remote_body.obj'),scale=[scale]*3,material=visual)
                builder.add_visual_from_file(str(ASSETS/'remote_buttons.obj'),scale=[scale]*3,material=button)
            else:
                builder.add_visual_from_file(str(ASSETS/'dock.obj'),scale=[scale]*3,material=visual)
            body = builder.build_kinematic(f'{name}_{i}') if kinematic else builder.build(f'{name}_{i}')
            self.remove_from_state_dict_registry(body)
            actors.append(body)
        tensor = lambda values: torch.as_tensor(values, device=self.device, dtype=torch.float32)
        self.object_parameters[name] = {
            'scale': tensor(signs), 'friction': tensor(frictions), 'mass_multiplier': tensor(density_scale),
            'color': tensor(colors), 'roughness': tensor(rough), 'specular': tensor(specular),
        }
        return Actor.merge(actors, name=name)

    def _load_scene(self, options):
        self._roi_registry = {}
        self.object_parameters = {}
        self.pair_scale = self._draw(.90,1.10).reshape(self.num_envs)
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.table = self.table_scene.table
        self.remote = self._build_prop('remote', kinematic=False)
        self.dock = self._build_prop('dock', kinematic=True)
        self.add_to_state_dict_registry(self.remote)
        self.add_to_state_dict_registry(self.dock)
        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose()
        self.camera_mount = builder.build_kinematic('camera_mount')
        for actor in (self.agent.robot, self.table, self.remote, self.dock):
            self.remove_object_from_greenscreen(actor)
        for actor in (self.agent.robot, self.table):
            self.remove_object_from_greenscreen_table(actor)
        self.gripper_links = [link for link in self.agent.robot.links
                              if link.name.split('-')[0] in GRIPPER_LINK_NAMES]
        self.register_roi_links('gripper', self.gripper_links)
        self.register_roi('remote', self.remote)
        self.register_roi('dock', self.dock)
        self._apply_robot_visual_randomization()
        self.rest_qpos = torch.as_tensor(DEFAULT_REST_QPOS, device=self.device)
        self.progress=DockProgress(self.num_envs,self.device)

    def _initialize_episode(self, env_idx, options):
        batch,device=len(env_idx),self.device
        self.table.set_pose(Pose.create_from_pq(p=TABLE_WORLD_POS.tolist(), q=TABLE_WORLD_QUAT.tolist(), device=device))
        self.agent.robot.set_pose(Pose.create_from_pq(p=[0.,0.,0.],q=euler2quat(0,0,np.pi/2),device=device))
        self.agent.reset(self.rest_qpos.expand(batch,-1).clone())
        scale=self.object_parameters['remote']['scale'][env_idx]
        dock_scale=self.object_parameters['dock']['scale'][env_idx]
        xy,yaw=sample_source(scale,dock_scale)
        quat=torch.zeros((batch,4),device=device)
        quat[:,0],quat[:,3]=torch.cos(yaw/2),torch.sin(yaw/2)
        z=.014*scale+.00035
        self.remote.set_pose(Pose.create_from_pq(p=torch.cat((xy,z[:,None]),dim=-1),q=quat))
        self.dock.set_pose(Pose.create_from_pq(p=[*DOCK_XY,0.],q=euler2quat(0.,0.,DOCK_YAW),device=device))
        zero=torch.zeros((batch,3),device=device)
        self.remote.set_linear_velocity(zero)
        self.remote.set_angular_velocity(zero)
        self.camera_mount.set_pose(self.sample_camera_poses(n=batch))
        self.progress.reset(env_idx)

    def _get_obs_sensor_data(self,apply_texture_transforms=True):
        obs=super()._get_obs_sensor_data(apply_texture_transforms)
        cam=obs.get('base_camera',{})
        for name,box in cam.get('roi_bboxes',{}).items():
            vis=torch.isin(cam['segmentation'][...,0],self._segmentation_ids_by_roi[name]).any((1,2))
            box[~vis]=0
        return obs

    def _get_obs_extra(self,info):
        return {'dist_to_rest_qpos':self._get_arm_target_qpos()-self.rest_qpos[:7]}

    def get_info(self):
        info=BaseEnv.get_info(self)
        info.update(remote_pose=self.remote.pose.raw_pose,dock_pose=self.dock.pose.raw_pose,
                    tcp_pose=self.agent.tcp_pose.raw_pose)
        return info

    def evaluate(self):
        scale=self.object_parameters['remote']['scale']
        ds=self.object_parameters['dock']['scale']
        obj=self.remote.pose.p
        rot=self.remote.pose.to_transformation_matrix()[:,:3,:3]
        dock_rot=self.dock.pose.to_transformation_matrix()[:,:3,:3]
        tip=obj-.069*scale[:,None]*rot[:,:,0]
        local=(dock_rot.transpose(1,2)@(tip-self.dock.pose.p)[:,:,None]).squeeze(-1)
        pad1,pad2=self.agent.finger1_pad.pose.p,self.agent.finger2_pad.pose.p
        grip=obj+scale[:,None]*(.034*rot[:,:,0]+.012*rot[:,:,2])
        jaw=torch.nn.functional.normalize(pad2-pad1,dim=-1)
        norm=lambda a,b:torch.linalg.vector_norm(self.scene.get_pairwise_contact_forces(a,b),dim=-1)
        fingers=torch.stack([norm(link,self.remote) for link in (self.agent.finger1_link,self.agent.finger2_link)],dim=-1)
        hit_table=self._compute_contact_mask(self.gripper_links,self.table,.1)
        hit_dock=self._compute_contact_mask(self.gripper_links,self.dock,.1)
        x=dict(scale=scale,dock_scale=ds,height=obj[:,2],reach=torch.linalg.vector_norm(grip-(pad1+pad2)/2,dim=-1),
               jaw_align=(jaw*rot[:,:,1]).sum(-1).abs(),pair=fingers.amin(-1)>.05,one_side=fingers.amax(-1)>.05,
               throat_x=local[:,0],throat_y=local[:,1],depth=.062*ds-local[:,2],up=rot[:,2,0],
               hand=self._compute_contact_mask(self.gripper_links,self.remote,.02),bad=hit_dock|hit_table,
               support=norm(self.remote,self.dock),object_table=norm(self.remote,self.table),
               settled=(self.remote.linear_velocity.norm(dim=-1)<.012)&(self.remote.angular_velocity.norm(dim=-1)<.25))
        offset=(pad1+pad2)/2-grip
        x.update(reach_xy=offset[:,:2].norm(dim=-1),reach_z=offset[:,2],span=(pad1-pad2).norm(dim=-1),
                 width_align=(rot[:,:,1]*dock_rot[:,:,1]).sum(-1).abs())
        local_mid=(rot.transpose(1,2)@(((pad1+pad2)/2-obj)[:,:,None])).squeeze(-1)
        mass=GEOMETRY['remote']['mass_kg']*scale.pow(3)*self.object_parameters['remote']['mass_multiplier']
        x.update(mid_long=local_mid[:,0],mid_width=local_mid[:,1],mid_up=local_mid[:,2],remote_weight_n=9.81*mass)
        status=self.progress.step(self.elapsed_steps,x)
        quality=side_grip_quality(x)
        load_ratio=x['object_table']/x['remote_weight_n']
        status['side_grip']=status['pair'] & (quality>=.5) & (load_ratio<=1.5)
        status['side_lift']=status['side_grip'] & status['lift']
        status['stage_reward']=task_reward(x,status)
        note(self,x['reach'],status)
        return dict(status,reach_m=x['reach'],depth_m=x['depth'],height_m=x['height'],
                    xy_error_m=local[:,:2].norm(dim=-1),upright=x['up'],table_contact=hit_table,
                    receiver_contact=hit_dock,dock_support_n=x['support'])

    def compute_dense_reward(self,obs,action,info):
        return info['stage_reward']

    def compute_normalized_dense_reward(self,obs,action,info):
        return info['stage_reward']/17.
