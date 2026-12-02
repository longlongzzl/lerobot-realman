"""tower4 environment draft. install() only registers; it never creates a sim.

TOWER4_STAGE=1: original delta gripper, A(4cm) onto B(5cm).
TOWER4_STAGE=2 (default): absolute gripper, C(3cm) onto direct-reset A/B.
One stage per process. No gym.make remapping and no shared robot mutation.
"""
import ast
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

from tower4_geometry import load_offsets, separated, world_a, yaw

HERE = Path(__file__).resolve().parent
ROOT = HERE
ENV_ID = 'RM75StackTower3-v1'
SOURCE_SHA = '7303c897eec9de8639cd6dce43559f978f4e9099b6c118667cd617815e2ff5a1'
# Fixed semantic colors: A (middle) red, B (base) blue, C (top) green.
FIXED_CUBE_RGBA = ((.85,.12,.10,1.),(.10,.25,.85,1.),(.12,.75,.20,1.))
_installed = None


def _trace_partial_reset(u, phase, ids, invalid=None):
    """Opt-in READBACK only; never steps, evaluates, restores, or retries."""
    trace_dir = os.environ.get('TOWER4_RESET_TRACE_DIR')
    if not trace_dir or len(ids) == u.num_envs or u.tower4_stage != 2:
        return
    import json
    import time
    import traceback
    import torch
    errors = {}
    def plain(value):
        if torch.is_tensor(value):return value.detach().cpu().tolist()
        if hasattr(value,'tolist'):return value.tolist()
        if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [plain(v) for v in value]
        return value
    def capture(name, fn):
        try:return plain(fn())
        except Exception as exc:
            errors[name]=repr(exc)
            return None
    if phase == 'before_super':
        u._tower4_trace_attempt = getattr(u,'_tower4_trace_attempt',0)+1
    selected = ids.detach().cpu().tolist()
    actors = {}
    for name in ('physical_a','physical_b','cube_c'):
        actor=getattr(u,name,None)
        if actor is None:continue
        actors[name]=dict(
            pose=capture(name+'.pose',lambda actor=actor:actor.pose.raw_pose),
            linear_velocity=capture(name+'.linear_velocity',lambda actor=actor:actor.linear_velocity),
            angular_velocity=capture(name+'.angular_velocity',lambda actor=actor:actor.angular_velocity))
    samples={}
    for dest in selected:
        index=getattr(u,'_tower4_sampled_rows',{}).get(dest)
        row=(u._tower4_bank[index] if index is not None else None)
        samples[str(dest)]=dict(index=index,row=plain(row),
            expected_a_xy=world_a(row) if row is not None else None,
            expected_a_z=.07,expected_b_z=.025)
    controllers={}
    for name,c in u.agent.controller.controllers.items():
        controllers[name]={key:capture(name+'.'+key,lambda c=c,key=key:getattr(c,key))
            for key in ('_target_qpos','_start_qpos','_step_size','_step') if hasattr(c,key)}
    contacts={}
    targets={'A':u.physical_a,'B':u.physical_b,'C':u.cube_c,'table':u.table_scene.table}
    for name,actor in targets.items():
        contacts[name]=dict(
            gripper_touch=capture('contacts.'+name,lambda actor=actor:u._compute_contact_mask(u.gripper_links,actor)),
            per_gripper_link_force={link.name:capture('force.'+name+'.'+link.name,
                lambda link=link,actor=actor:u.scene.get_pairwise_contact_forces(link,actor)) for link in u.gripper_links})
    metrics={}
    for dest in selected:
        metrics[str(dest)]=capture('lower_metrics.'+str(dest),lambda dest=dest:dict(
            xy_dist=torch.linalg.norm(u.physical_a.pose.p[dest,:2]-u.physical_b.pose.p[dest,:2]),
            height_residual=u.physical_a.pose.p[dest,2]-u.physical_b.pose.p[dest,2]-.045,
            a_up_z=1-2*u.physical_a.pose.q[dest,1:3].square().sum(),
            b_up_z=1-2*u.physical_b.pose.q[dest,1:3].square().sum()))
    record=dict(phase=phase,pid=os.getpid(),wall_time=time.time(),
        attempt=getattr(u,'_tower4_trace_attempt',0),selected_ids=selected,
        invalid_ids=plain(invalid),scene_generation=u._tower4_generation,
        scene_reset_mask=capture('reset_mask',lambda:u.scene._reset_mask),
        actors=actors,sample_rows=samples,lower_metrics=metrics,controllers=controllers,
        robot_qpos=capture('robot_qpos',lambda:u.agent.robot.get_qpos()),
        robot_qvel=capture('robot_qvel',lambda:u.agent.robot.get_qvel()),
        robot_base_pose=capture('robot_base_pose',lambda:u.agent.robot.pose.raw_pose),
        tcp_pose=capture('tcp_pose',lambda:u.agent.tcp.pose.raw_pose),contacts=contacts,
        physics_state=capture('physics_state',lambda:u.get_state_dict()),
        sim_state=capture('sim_state',lambda:u.scene.get_sim_state()),
        elapsed=capture('elapsed',lambda:u._elapsed_steps),
        tower_failed=capture('tower_failed',lambda:u.tower_failed),
        read_errors=errors,
        note='Getter readback after existing sync/fetch points; no extra physics, evaluation or reset. All rows retained to diagnose mask/keep changes.')
    try:
        folder=Path(trace_dir);folder.mkdir(parents=True,exist_ok=True)
        path=folder/('partial_reset_trace_'+str(os.getpid())+'.jsonl')
        payload=json.dumps(record,ensure_ascii=False)
        with path.open('a',encoding='utf-8') as stream:
            stream.write(payload+'\n');stream.flush();os.fsync(stream.fileno())
        if invalid is not None and len(invalid):
            failure=folder/('lower_assert_failure_'+str(os.getpid())+'_'+str(record['attempt'])+'.json')
            failure.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    except Exception:
        # Preserve the original environment assert as the cause of termination.
        traceback.print_exc()


def _save_keep_controllers(controllers, keep, num_envs):
    """Snapshot only controller runtime fields, never config/RNG/physics."""
    saved = {}
    for name, controller in controllers.items():
        fields = {}
        for key in ('_target_qpos', '_start_qpos', '_step_size', '_step'):
            if not hasattr(controller, key):
                continue
            value = getattr(controller, key)
            if hasattr(value, 'clone') and hasattr(value, 'shape'):
                per_row = value.ndim > 0 and value.shape[0] == num_envs
                fields[key] = ('rows' if per_row else 'shared',
                               value[keep].clone() if per_row else value.clone())
            else:
                fields[key] = ('shared', copy.deepcopy(value))
        saved[name] = fields
    return saved


def _restore_keep_controllers(controllers, keep, saved):
    """Keep old per-row buffers; selected rows retain native reset targets."""
    for name, fields in saved.items():
        controller = controllers[name]
        for key, (kind, value) in fields.items():
            if kind == 'rows':
                getattr(controller, key)[keep] = value
            else:
                setattr(controller, key, value.clone() if hasattr(value, 'clone')
                        else copy.deepcopy(value))
        if getattr(controller, '_target_qpos', None) is not None:
            controller.set_drive_targets(controller._target_qpos)


def _set_material_color(material, rgba):
    """Prefer the current SAPIEN property; accept old method-only bindings."""
    try:
        material.base_color = rgba
    except (AttributeError, TypeError):
        material.set_base_color(rgba)


def _module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install():
    global _installed
    stage = int(os.environ.get('TOWER4_STAGE', '2'))
    if stage not in (1, 2):
        raise ValueError('TOWER4_STAGE must be 1 or 2')
    if _installed is not None:
        if _installed[0] != stage:
            raise RuntimeError('Use a separate process for each stage')
        return _installed[1]
    # Validate external distribution before importing the simulator.
    offsets_path = Path(os.environ.get('TOWER4_OFFSETS', ROOT / 'pi1_offsets.json'))
    bank, metadata = load_offsets(offsets_path) if stage == 2 else (None, {})
    import numpy as np
    import torch
    import sapien
    from sapien.render import RenderBodyComponent
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.structs.pose import Pose

    # Execute verified source in a private namespace, stripping only its old
    # registration decorator; never override the installed StackCube env ID.
    source = HERE / 'task_source_frozen.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise RuntimeError('Frozen source hash mismatch')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    tree.body = [node for node in tree.body if not (
        isinstance(node,ast.ImportFrom) and node.module == 'mani_skill.agents.robots.realman'
        and any(n.name == 'RM75Robot' for n in node.names))]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == 'RM75StackCubeEnv':
            node.decorator_list = []
            # ROI metadata is independent of background compositing. The frozen
            # getter otherwise returns early when rgb_overlay_mode == 'none'.
            getter = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '_get_obs_sensor_data')
            guards = [n for n in getter.body if isinstance(n, ast.If) and ast.dump(n.test) == ast.dump(ast.parse("self.rgb_overlay_mode == 'none'", mode='eval').body)]
            if len(guards) != 1 or len(guards[0].body) != 1 or not isinstance(guards[0].body[0], ast.Return):
                raise RuntimeError('Frozen ROI/overlay guard shape changed')
            getter.body.remove(guards[0])
            # Preserve the original auxiliary foreground supervision without
            # enabling RGB background compositing or augmentation.
            getter.body[-1:-1] = ast.parse('''
if self.rgb_overlay_mode == "none":
    ids = torch.unique(torch.cat([link.per_scene_id for link in self.agent.robot.links] + [self.cube_a.per_scene_id,self.cube_b.per_scene_id,self.cube_c.per_scene_id]))
    for cam_data in obs.values():
        if "segmentation" in cam_data:
            cam_data["mask"] = torch.isin(cam_data["segmentation"][...,0], ids)[...,None]
''').body

    import types
    src = types.ModuleType('_tower4_task_source')
    src.__file__ = str(source); sys.modules[src.__name__] = src
    import mani_skill.agents.robots.realman
    from mani_skill.agents.registration import REGISTERED_AGENTS
    src.RM75Robot = REGISTERED_AGENTS['RM75'].agent_cls
    exec(compile(tree, str(source), 'exec'), src.__dict__)
    Base = src.RM75StackCubeEnv
    # Reuse exact old v4c reward code on this private class only.
    old_alias = sys.modules.get('stack_cube_5cm_v44_source')
    sys.modules['stack_cube_5cm_v44_source'] = src
    try:
        reward_module = _module('_tower4_reward', 'reward_v4c_frozen.py')
        reward_module.install()
    finally:
        if old_alias is None:
            del sys.modules['stack_cube_5cm_v44_source']
        else:
            sys.modules['stack_cube_5cm_v44_source'] = old_alias
    Base._sample_one_light = _module('_tower4_light', 'std_light_frozen.py')._sample_one_light_std
    # Camera pose is fixed: retain the upstream control hook without the
    # Stack task's per-control camera rewrite/apply. Private class only.
    def fixed_camera_control_hook(self):
        return super(Base, self)._before_control_step()
    Base._before_control_step = fixed_camera_control_hook


    robot_uid = 'RM75'
    if stage == 2:
        from mani_skill.agents.registration import register_agent, REGISTERED_AGENTS
        RM75Robot = REGISTERED_AGENTS['RM75'].agent_cls

        @register_agent()
        class Tower4AbsoluteRM75(RM75Robot):
            uid = 'RM75Tower4Absolute'

            @property
            def _controller_configs(self):
                cfg = copy.deepcopy(super()._controller_configs)
                g = cfg['pd_joint_target_delta_pos']['gripper']
                g.lower, g.upper = 0., .91
                g.use_delta, g.use_target, g.normalize_action = False, False, True
                return cfg
        robot_uid = Tower4AbsoluteRM75.uid

    def sync(u):
        if u.gpu_sim_enabled:
            u.scene._gpu_apply_all(); u.scene._gpu_fetch_all()

    @register_env(ENV_ID, max_episode_steps=100 if stage == 1 else 200)
    class Tower4(Base):
        SUPPORTED_ROBOTS = ['RM75', 'RM75Tower4Absolute']

        def __init__(self, *args, **kwargs):
            self.tower4_stage = stage
            self._tower4_initializing = True
            self._tower4_generation = 0
            self._tower4_bank = bank
            self._tower4_offsets_metadata = metadata
            self._tower4_settle_steps = int(os.environ.get('TOWER4_SETTLE_STEPS', '20'))
            if self._tower4_settle_steps < 1:
                raise ValueError('Direct-reset tower must settle for at least one control step')
            if kwargs.get('robot_uids', robot_uid) not in (robot_uid, 'RM75'):
                raise ValueError('Unsupported robot')
            kwargs['robot_uids'] = robot_uid
            if kwargs.get('control_mode', 'pd_joint_target_delta_pos') != 'pd_joint_target_delta_pos':
                raise ValueError('Preserve original arm controller')
            if kwargs.get('reset_state_ratio', 0):
                raise ValueError('tower4 does not restore old physics-state banks')
            dr = kwargs.get('domain_randomization_config', {})
            dr = copy.deepcopy(dr.dict() if hasattr(dr, 'dict') else dr)
            dr.update(cube_half_size_range=[.02, .02], max_camera_offset=[0.]*3,
                      camera_target_noise=0., camera_view_rot_noise=0.,
                      camera_fov_noise=0., randomize_lighting=True,
                      use_background_randomlization=True, robot_color=None,
                      robot_roughness_range=[.6,.6], robot_metallic_range=[0.,0.],
                      robot_specular_range=[.25,.25],
                      target_wood_color_probability=.6, target_green_color_probability=.2)
            kwargs['domain_randomization_config'] = dr
            kwargs['domain_randomization'] = True  # Keep the Stack standard light sampler active.
            for key in ('background_images_dir','table_texture_dir','greenscreen_overlay_path'):
                if not kwargs.get(key):
                    raise ValueError(f'Missing Stack visual asset {key}')
            self._rgb_overlay_images = {}
            self._objects_to_remove_from_greenscreen = []
            self._objects_to_remove_from_greenscreen_no_table = []
            self._visual_generation = -1
            self._light_samples = None
            kwargs['base_camera_settings'] = dict(
                pos=[.7035496563941342,-.3293347125034253,.483487136398154],
                target=[-.62,.415,-.205], fov=.7557)
            kwargs['spawn_box_pos'], kwargs['spawn_box_half_size'] = [.25,.05], .1
            super().__init__(*args, **kwargs)

        def _load_scene(self, options):
            self._tower4_initializing = True
            self.stage = 1
            super()._load_scene(options)
            self._tower4_generation += 1
            self.physical_a, self.physical_b = self.cube_a, self.cube_b
            self.lower_a, self.base_b = self.physical_a, self.physical_b
            self.a_half = self.cube_half_sizes.clone()
            self.b_half = self.target_cuboid_half_sizes.clone()
            self.c_half = torch.full((self.num_envs,), .015, device=self.device)
            self.cube_c = self._build_cube_actor(
                'cube_c', np.tile(FIXED_CUBE_RGBA[2], (self.num_envs,1)), density=800.,
                half_sizes=self.c_half[:,None].repeat(1,3))
            self.add_to_state_dict_registry(self.cube_c)
            self.remove_object_from_greenscreen(self.cube_c)
            for actor in (self.physical_a, self.physical_b, self.cube_c):
                rough = Base._sample_robot_material_values(self,(.3,.9))
                spec = Base._sample_robot_material_values(self,(0.,1.))
                for j, raw in enumerate(actor._objs):
                    body = getattr(raw, 'entity', raw).find_component_by_type(RenderBodyComponent)
                    if body is None:
                        raise RuntimeError('Missing cube render body')
                    for shape in body.render_shapes:
                        for part in shape.parts:
                            part.material.roughness = float(rough[j])
                            part.material.specular = float(spec[j])
            self.stable_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
            self.last_check = torch.full_like(self.stable_count, -1)
            self.tower_failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        def _physical_aliases(self):
            self.stage = 1
            self.cube_a, self.cube_b = self.physical_a, self.physical_b
            self.cube_half_sizes = torch.full((self.num_envs,), .02, device=self.device)
            self.target_cuboid_half_sizes = torch.full((self.num_envs,3), .025, device=self.device)
            self.target_cuboid_half_height = self.target_cuboid_half_sizes[:,2]

        def sample_camera_poses(self, n, settings=None):
            settings = self.base_camera_settings if settings is None else settings
            return src.sapien_utils.look_at(eye=settings['pos'], target=settings['target'], device=self.device)

        def _sample_one_light(self):
            sample=super()._sample_one_light()
            ambient,direction,_,_,intensity=sample
            current=dict(ambient=float(ambient[0]),elevation_deg=float(np.rad2deg(np.arcsin(-direction[2]))),intensity=float(intensity[0]))
            if self._light_samples is None:
                self._light_samples={key:[v,v] for key,v in current.items()}
            else:
                for key,v in current.items():
                    bounds=self._light_samples[key]
                    bounds[0],bounds[1]=min(v,bounds[0]),max(v,bounds[1])
            return sample

        def _after_reconfigure(self, options):
            self.aug=torch.nn.Identity()
            return super()._after_reconfigure(options)

        def _green_sceen_rgb(self,rgb,segmentation,overlay_img):
            # Use the Stack compositing mask and sampled background, with no RGB recoloring.
            _,composite,mask=super()._green_sceen_rgb(rgb,segmentation,overlay_img)
            if self._visual_generation != self._tower4_generation:
                from visual_binding import rendered_input
                self._visual_binding=rendered_input(self,rgb,segmentation,composite)
                self._visual_generation=self._tower4_generation
            return composite,composite,mask

        def _sample_robot_material_values(self, value_range):
            if value_range[0] != value_range[1]:
                raise ValueError('Lighting-only variant requires fixed material parameters')
            return np.full(self.num_envs, value_range[0])

        def _sample_random_colors(self):
            return np.tile(FIXED_CUBE_RGBA[0], (self.num_envs,1))

        def _sample_target_cuboid_colors(self):
            return np.tile(FIXED_CUBE_RGBA[1], (self.num_envs,1))

        def _apply_cube_visual_randomization(self, env_idx):
            # Fixed semantic identity, including partial resets; no color RNG.
            for dest in env_idx.long().tolist():
                for actor, rgba in zip((self.physical_a,self.physical_b,self.cube_c), FIXED_CUBE_RGBA):
                    raw = actor._objs[dest]
                    body = getattr(raw,'entity',raw).find_component_by_type(RenderBodyComponent)
                    if body is None:
                        raise RuntimeError('Missing cube render body')
                    for shape in body.render_shapes:
                        for part in shape.parts:
                            _set_material_color(part.material,list(rgba))

        def _set_rows(self, actor, ids, rows):
            pose = actor.pose.raw_pose.clone()
            pose[ids] = torch.as_tensor(rows, device=self.device, dtype=pose.dtype)
            actor.set_pose(Pose.create(pose[ids]))
            for key in ('linear_velocity', 'angular_velocity'):
                v = getattr(actor, key).clone(); v[ids] = 0
                setattr(actor, key, v[ids])

        def _initialize_physical_rows(self, ids):
            """Selected-row replacement for the frozen table/full-qpos reset.

            BaseEnv owns scene._reset_mask here. All setters receive exactly
            len(ids) rows; TableSceneBuilder.initialize is intentionally bypassed.
            Its table/base/robot initialization is performed explicitly below.
            """
            batch = len(ids)
            self.table_scene.table.set_pose(Pose.create_from_pq(
                p=src.TABLE_WORLD_POS.tolist(),q=src.TABLE_WORLD_QUAT.tolist(),device=self.device))
            self.agent.robot.set_pose(Pose.create_from_pq(
                p=[0,0,0],q=[np.sqrt(.5),0,0,np.sqrt(.5)],device=self.device))
            q = self.rest_qpos[None].repeat(batch,1).clone()
            if q.shape[-1] != self.agent.robot.get_qpos().shape[-1]:
                raise RuntimeError('Frozen home qpos width differs from robot DOF')
            noise = (self.domain_randomization_config.initial_qpos_noise_scale
                     if self.domain_randomization else self.robot_init_qpos_noise)
            q += torch.randn_like(q)*float(noise)
            # Crucial: agent.reset gets a selected-row qpos tensor, never num_envs.
            self.agent.reset(q)
            self.agent.robot.set_qvel(torch.zeros_like(q))
            bxy = self._compute_target_cube_xy(batch)
            axy = torch.rand((batch,2),device=self.device)*.2 + torch.tensor([.15,-.05],device=self.device)
            bad = torch.linalg.norm(axy-bxy,dim=-1)<.08
            for _ in range(8):
                if not bool(bad.any()):break
                axy[bad] = torch.rand((int(bad.sum()),2),device=self.device)*.2+torch.tensor([.15,-.05],device=self.device)
                bad = torch.linalg.norm(axy-bxy,dim=-1)<.08
            # Match the frozen initializer's bounded eight retries exactly;
            # its .08 separation is a sampling heuristic, not a new hard gate.
            identity = torch.tensor([1.,0,0,0],device=self.device).repeat(batch,1)
            ap = torch.cat((axy,torch.full((batch,1),.02,device=self.device),identity),dim=1)
            bp = torch.cat((bxy,torch.full((batch,1),.025,device=self.device),identity),dim=1)
            self._set_rows(self.physical_a,ids,ap)
            self._set_rows(self.physical_b,ids,bp)
            self._apply_cube_visual_randomization(ids)
            camera = self.sample_camera_poses(n=batch)
            self.camera_mount.set_pose(camera)
            if not hasattr(self,'_retry4'):
                self._retry4 = reward_module.FailureState(self.num_envs,self.device)
            self._retry4.reset(ids)

        def _clear_selected_contacts(self,ids):
            keep_mask=torch.ones(self.num_envs,device=self.device,dtype=torch.bool);keep_mask[ids]=False
            keep=keep_mask.nonzero().flatten()
            preserved={g:{k:v[keep].clone() for k,v in fields.items()} for g,fields in self.get_state_dict().items()} if len(keep) else None
            for actor,height in [(self.physical_a,.25),(self.physical_b,.40),(self.cube_c,.55)]:
                pose=actor.pose.raw_pose[ids].clone();pose[:,2]=height
                self._set_rows(actor,ids,pose)
            sync(self)
            for _ in range(2):
                self.scene.step()
                if self.gpu_sim_enabled:self.scene._gpu_fetch_all()
                if preserved is not None:self.set_state_dict(preserved,keep);sync(self)

        def _initialize_episode(self, env_idx, options):
            self._tower4_initializing = True
            self._physical_aliases()
            ids = env_idx.long()
            if len(ids) == self.num_envs:
                # Preserve original full-reset RNG/noise/order, including the
                # TableSceneBuilder path used by the running pi1 evaluation.
                super()._initialize_episode(ids, options)
            else:
                self._initialize_physical_rows(ids)
                self._clear_selected_contacts(ids)
            self._tower4_pending_ids = ids.clone()
            sync(self)
            if stage == 2:
                arows, brows = [], []
                self._tower4_sampled_rows = getattr(self, '_tower4_sampled_rows', {})
                for dest in ids.tolist():
                    k = int(self._batched_episode_rng[dest].choice(len(bank)))
                    row = bank[k]; by = float(row['b_yaw']); ay = by+float(row['a_rel_yaw'])
                    axy = (np.asarray(row['b_xy'])+np.clip(np.asarray(world_a(row))-np.asarray(row['b_xy']),-.01,.01)).tolist()
                    brows.append([*row['b_xy'], .025, np.cos(by/2),0,0,np.sin(by/2)])
                    arows.append([*axy, .07, np.cos(ay/2),0,0,np.sin(ay/2)])
                    self._tower4_sampled_rows[dest] = k
                self._set_rows(self.physical_b, ids, brows)
                self._set_rows(self.physical_a, ids, arows)
                q = self.agent.robot.get_qpos().clone()
                if q.shape[1] != len(self.rest_qpos):
                    raise RuntimeError('Frozen home qpos width differs from robot DOF')
                q[ids] = self.rest_qpos
                q[ids, len(self.agent.arm_joint_names):] = 0.
                self.agent.robot.set_qpos(q[ids])
                v = self.agent.robot.get_qvel().clone(); v[ids] = 0.
                self.agent.robot.set_qvel(v[ids])
            sync(self)
            # Actual footprint rejection, including yaw. No obsolete A->B corridor.
            crows = []
            for dest in ids.tolist():
                rng = self._batched_episode_rng[dest]
                ap = self.physical_a.pose.raw_pose[dest].detach().cpu().tolist()
                bp = self.physical_b.pose.raw_pose[dest].detach().cpu().tolist()
                for attempt in range(4096):
                    xy = rng.uniform([.15,-.05], [.35,.15]).tolist()
                    if (np.linalg.norm(np.asarray(xy)-np.asarray(bp[:2]))>=.08 and np.linalg.norm(np.asarray(xy)-np.asarray(ap[:2]))>=.08 and separated(xy,0.,.03,ap[:2],yaw(ap[3:]),.04)
                            and separated(xy,0.,.03,bp[:2],yaw(bp[3:]),.05)):
                        break
                else:
                    raise RuntimeError('C non-overlap rejection exhausted')
                crows.append([*xy,.015,1.,0.,0.,0.])
            self._set_rows(self.cube_c, ids, crows)
            sync(self)
            _trace_partial_reset(self,'after_initialize',ids)
            # Keep guard on: BaseEnv may call get_info/evaluate before reset returns.

        def begin_stage2(self, ids=None):
            ids = torch.arange(self.num_envs, device=self.device) if ids is None else ids.long()
            self.lower_a, self.base_b = self.physical_a, self.physical_b
            self.a_half = torch.full((self.num_envs,), .02, device=self.device)
            self.b_half = torch.full((self.num_envs,3), .025, device=self.device)
            self.cube_a, self.cube_b = self.cube_c, self.lower_a
            self.cube_half_sizes = self.c_half
            self.target_cuboid_half_sizes = self.a_half[:,None].repeat(1,3)
            self.target_cuboid_half_height = self.a_half
            self.stage = 2
            self.stable_count[ids] = 0; self.last_check[ids] = -1; self.tower_failed[ids] = False
            self._retry4.reset(ids)

        def _refresh_rois(self):
            self.register_roi('cube_a', self.cube_a)
            self.register_roi('cube_b', self.cube_b)
            for name, links in self._roi_registry.items():
                ids = [obj.per_scene_id for obj in links if obj is not None]
                if ids:
                    self._segmentation_ids_by_roi[name] = torch.unique(torch.cat(ids))
            for name,obj in [('cube_a',self.cube_a), ('cube_b',self.cube_b)]:
                assert torch.equal(self._segmentation_ids_by_roi[name], torch.unique(obj.per_scene_id))

        def reset(self,*args,**kwargs):
            import json
            for retry in range(5):
                obs,info=self._reset_once(*args,**kwargs)
                if stage!=2:return obs,info
                ids=self._tower4_pending_ids
                bad=self._reset_bad
                rec=dict(pid=os.getpid(),retry=retry,candidates=len(ids),rejected=int(bad.sum()),
                    max_displacement=float(self._reset_displacement.max()),max_tilt_deg=float(torch.rad2deg(self._reset_tilt).max()),
                    bad_ids=ids[bad].tolist())
                path=Path(os.environ.get('TOWER4_RESET_AUDIT',str(HERE/'reset_audit.jsonl')))
                with path.open('a') as f:f.write(json.dumps(rec)+'\n')
                if not bool(bad.any()):return obs,info
                if retry==4:
                    rec['failed_after_five']=True
                    with path.open('a') as f:f.write(json.dumps(rec)+'\n')
                    raise RuntimeError(('reset failed after five samples',rec))
                kwargs=dict(kwargs);kwargs['options']=dict(kwargs.get('options') or {},reconfigure=False,env_idx=ids[bad].clone())

        def _reset_once(self, *args, **kwargs):
            partial_controllers = None
            reset_options = kwargs.get('options')
            if reset_options is None and len(args) > 1:
                reset_options = args[1]
            requested_ids = (reset_options or {}).get('env_idx')
            if requested_ids is not None and len(requested_ids) != self.num_envs:
                partial_mask = torch.ones(self.num_envs,device=self.device,dtype=torch.bool)
                partial_mask[torch.as_tensor(requested_ids,device=self.device,dtype=torch.long)] = False
                controller_keep = partial_mask.nonzero().flatten()
                partial_controllers = _save_keep_controllers(
                    self.agent.controller.controllers, controller_keep, self.num_envs)
                _trace_partial_reset(self,'before_super',torch.as_tensor(
                    requested_ids,device=self.device,dtype=torch.long))
            self._tower4_initializing = True
            generation = self._tower4_generation
            _, initial_info = super().reset(*args, **kwargs)
            if partial_controllers is not None:
                _restore_keep_controllers(self.agent.controller.controllers,
                                          controller_keep, partial_controllers)
                _trace_partial_reset(self,'after_super_and_controller_restore',self._tower4_pending_ids)
            ids = self._tower4_pending_ids
            if stage == 2:
                keep_mask = torch.ones(self.num_envs,device=self.device,dtype=torch.bool)
                keep_mask[ids] = False
                keep = keep_mask.nonzero().flatten()
                # BaseEnv has already reset the selected controllers with its
                # native scene reset mask. Never reset the entire controller here.
                preserved = None
                if len(keep):
                    preserved = {g:{k:v[keep].clone() for k,v in fields.items()}
                                 for g,fields in self.get_state_dict().items()}
                for name,c in self.agent.controller.controllers.items():
                    if getattr(c,'_target_qpos',None) is not None:
                        c.set_drive_targets(c._target_qpos)
                sync(self)
                _trace_partial_reset(self,'pre_settle',ids)
                before_a=self.physical_a.pose.p[ids].clone()
                # Raw physics only: no policy actions, rewards, counters or IK.
                for _ in range(round(self._tower4_settle_steps * self.sim_freq / self.control_freq)):
                    self.scene.step()
                    if preserved is not None:
                        if self.gpu_sim_enabled:
                            self.scene._gpu_fetch_all()
                        # Native indexed state setter handles actor/articulation
                        # masks. Restore after EACH substep, not just at the end.
                        self.set_state_dict(preserved,keep)
                        sync(self)
                if self.gpu_sim_enabled:
                    self.scene._gpu_fetch_all()
                _trace_partial_reset(self,'post_settle',ids)
                self._reset_displacement=torch.linalg.norm(self.physical_a.pose.p[ids]-before_a,dim=-1)
                self._reset_tilt=torch.acos((1-2*self.physical_a.pose.q[ids,1:3].square().sum(-1)).clamp(-1,1))
                self.begin_stage2(ids)
            if partial_controllers is not None:
                _restore_keep_controllers(self.agent.controller.controllers,
                                          controller_keep, partial_controllers)
                sync(self)
                _trace_partial_reset(self,'after_final_controller_restore',ids)
            self._refresh_rois()
            self._elapsed_steps[ids] = 0
            self._tower4_initializing = False
            self._tower4_reset_eval_ids = ids
            try:
                info = self.get_info()
            finally:
                self._tower4_reset_eval_ids = None
            if stage == 2:
                invalid = ids[~info['lower_intact'][ids]]
                _trace_partial_reset(self,'before_lower_assert',ids,invalid)
                self._reset_bad=(self._reset_displacement>=.002)|(self._reset_tilt>=np.deg2rad(3))|(~info['lower_intact'][ids])
            info['reconfigure'] = self._tower4_generation > generation
            info['tower4_stage'] = stage
            info['tower4_scene_generation'] = self._tower4_generation
            if (kwargs.get('options') or {}).get('reconfigure') and not info['reconfigure']:
                raise RuntimeError('Requested reconfigure did not rebuild scene')
            obs = self.get_obs(info=info)
            info = self._append_visual_info(obs,info)
            if 'rgb' in self.obs_mode:
                assert all('roi_bbox_0_'+k in info for k in ('gripper','cube_a','cube_b'))
            return obs,info

        def evaluate(self):
            info = super().evaluate()
            if stage == 2 and not self._tower4_initializing and self.stage == 2:
                # Existing stage2.py semantics, with fixed physical B/A heights.
                a,b = self.lower_a,self.base_b
                upright = lambda obj: (1-2*obj.pose.q[:,1:3].square().sum(-1)) >= np.cos(np.pi/6)
                lower = ((torch.linalg.norm(a.pose.p[:,:2]-b.pose.p[:,:2],dim=-1)<.02)
                         & ((a.pose.p[:,2]-b.pose.p[:,2]-.025-self.a_half).abs()<.01)
                         & upright(a) & upright(b))
                resetting = getattr(self,'_tower4_reset_eval_ids',None)
                update_mask = torch.ones_like(lower) if resetting is None else torch.zeros_like(lower)
                if resetting is not None:update_mask[resetting] = True
                self.tower_failed |= ~lower & update_mask
                on = ((info['cubeA_to_target_xy_dist'] <= torch.minimum(self.a_half,self.c_half)*2/3)
                      & (info['cubeA_height_error'] < .01))
                touch = (info['robot_touching_cubeA'] | self._compute_contact_mask(self.gripper_links,a)
                         | self._compute_contact_mask(self.gripper_links,b))
                stable = (info['cubeA_is_stable'] & (torch.linalg.norm(a.linear_velocity,dim=-1)<.05)
                          & (torch.linalg.norm(a.angular_velocity,dim=-1)<.5)
                          & (torch.linalg.norm(b.linear_velocity,dim=-1)<.05)
                          & (torch.linalg.norm(b.angular_velocity,dim=-1)<.5))
                good = on & lower & ~touch & stable & info['robot_static'] & ~self.tower_failed
                fresh = (self.elapsed_steps != self.last_check) & update_mask
                self.stable_count = torch.where(fresh,torch.where(good,self.stable_count+1,0),self.stable_count)
                self.last_check = torch.where(fresh,self.elapsed_steps,self.last_check)
                info.update(cubeA_on_cubeB=on,release_ready=on&touch&lower,
                            placed_after_release=on&~touch&lower,goal_cube_toppled=~lower,
                            success=(self.stable_count>=20)&~self.tower_failed,
                            fail=self.tower_failed.clone(),tower_stable_steps=self.stable_count.clone(),lower_intact=lower)
            info.update(cubeA_pose=self.cube_a.pose.raw_pose,cubeB_pose=self.cube_b.pose.raw_pose,
                        tcp_pose=self.agent.tcp.pose.raw_pose)
            return info

    # Preserve 21-dimensional private state at the vector boundary.
    from mani_skill.vector.wrappers import gymnasium as vector
    previous = vector.get_infos
    def get_infos(env_id, info):
        if env_id == ENV_ID:
            return torch.cat([info[k] for k in ('cubeA_pose','cubeB_pose','tcp_pose')], -1)
        return previous(env_id,info)
    vector.get_infos = get_infos
    _installed = (stage,Tower4)
    return Tower4
