"""Native paper-observation audit and unmodified PPO learner for RM75 remote docking."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import gymnasium as gym
import numpy as np
from sapien.physx import PhysxRigidDynamicComponent
from sapien.render import RenderBodyComponent
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import abs_gripper
from home_audit import observe_reset,verify_distribution
from print_material_audit import geometry as read_print_geometry
from camera_contract import CROP_RESIZE, EYE, FOV, RAW_K, audit_native, nominal_k
from paper_dock_env import ENV_ID, HORIZON, ROIS
import ppo_rgb


ROOT = Path(__file__).resolve().parent
HOST_ROOT = Path('/myhome/lpy')
PPO_HASH = '45368e05a7da0b9658019c677d26be1b48a6aff879a728f0d0e6082a399ec939'
SEED = 120129
TRAIN_ENVS = 64
EVAL_ENVS = 16


def dump(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def source_paths():
    if os.environ.get('DOCK_PAPER_HOST') == '2222':
        root = Path('/data4/py/baseline_resources')
        return {'background_images_dir': str(root / 'test2017'),
                'table_texture_dir': str(root / 'wood_texture_650'),
                'greenscreen_overlay_path': str(root / 'greenscreen.png')}
    return {'background_images_dir': str(HOST_ROOT / 'lerobot-sim2real/test2017'),
            'table_texture_dir': str(HOST_ROOT / 'wood_texture_650'),
            'greenscreen_overlay_path': str(HOST_ROOT / 'lerobot-sim2real/greenscreen.png')}


def prepare():
    assert hashlib.sha256(Path(ppo_rgb.__file__).read_bytes()).hexdigest() == PPO_HASH
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ['STACK_GRIPPER'] = 'abs'
    abs_gripper.install()
    import mani_skill.vector.wrappers.gymnasium as vector
    original_get_infos = ppo_rgb.get_infos

    def get_infos(env_id, info):
        if env_id == ENV_ID:
            return torch.cat([info[k] for k in ('remote_pose', 'dock_pose', 'tcp_pose')], dim=-1)
        return original_get_infos(env_id, info)

    vector.get_infos = ppo_rgb.get_infos = get_infos


def materials(actor):
    rows = []
    for item in (actor.get_links() if hasattr(actor, 'get_links') else [actor]):
        for raw in item._objs:
            entity = getattr(raw, 'entity', raw)
            render = entity.find_component_by_type(RenderBodyComponent)
            if render is None:
                continue
            for shape in render.render_shapes:
                for part in shape.parts:
                    mat = part.material
                    rows.append([float(mat.roughness), float(mat.specular)])
    if not rows:
        raise RuntimeError(f'Material readback empty for {actor.name}')
    values = np.asarray(rows)
    assert np.min(values[:, 0]) >= 0.3 - 1e-6 and np.max(values[:, 0]) <= 0.9 + 1e-6
    assert np.min(values[:, 1]) >= -1e-6 and np.max(values[:, 1]) <= 1 + 1e-6
    return rows


def native_dock_geometry(env):
    signatures = {}
    for name in ('remote', 'dock'):
        actor = getattr(env, name)
        parameters = {key: values.detach().cpu().tolist() for key, values in env.object_parameters[name].items()}
        # ManiSkill's merged Actor stores entities in this runtime. The cups
        # themselves are rigid dynamic components, including the kinematic cup.
        bodies = [raw.find_component_by_type(PhysxRigidDynamicComponent)
                  if hasattr(raw, 'find_component_by_type') else raw for raw in actor._objs]
        assert all(body is not None for body in bodies), name
        shapes = [body.get_collision_shapes() for body in bodies]
        friction = np.array([group[0].get_physical_material().static_friction for group in shapes])
        np.testing.assert_allclose(friction, parameters['friction'], rtol=0, atol=1e-5)
        assert all(len(group) == (19 if name=="remote" else 14) for group in shapes)
        if name == 'remote':
            from paper_dock_env import GEOMETRY
            expected = GEOMETRY[name]['mass_kg'] * np.asarray(parameters['scale']) ** 3 * parameters['mass_multiplier']
            actual = [body.get_mass() for body in bodies]
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=0)
        signatures[name] = parameters
    return signatures


def native_table_textures(env):
    """Read back the texture already assigned to each rendered table material."""
    eligible = {Path(path).name for path in env._table_textures}
    names = []
    for raw in env.table._objs:
        entity = getattr(raw, 'entity', raw)
        render = entity.find_component_by_type(RenderBodyComponent)
        assert render is not None, 'Missing native table RenderBodyComponent'
        for shape in render.render_shapes:
            for part in shape.parts:
                texture = part.material.get_base_color_texture()
                assert texture is not None, 'Missing native table diffuse texture'
                name = Path(texture.get_filename()).name
                assert name in eligible, (name, 'Unexpected table diffuse texture')
                names.append(name)
    assert len(names) >= env.num_envs, 'Missing table texture readbacks'
    return names


def gpu_readback_mib():
    text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    return sum(int(line.split(',')[1]) for line in text.splitlines() if line.split(',')[0].strip() == str(os.getpid()))


def inspect_camera(env, obs, visibility):
    sensor = obs['sensor_data']['base_camera']
    params = obs['sensor_param']['base_camera']
    fov = env._sensor_configs['base_camera'].fov
    as_array = lambda key: params[key].detach().cpu().numpy() if torch.is_tensor(params[key]) else np.asarray(params[key])
    k, extrinsic, cam2world = [as_array(key) for key in ('intrinsic_cv', 'extrinsic_cv', 'cam2world_gl')]
    positions = env.camera_mount.pose.p.detach().cpu().numpy()
    error = audit_native(k, extrinsic, cam2world, positions, fov)
    assert sensor['rgb'].shape[1:] == (128, 128, 3) and sensor['rgb'].dtype == torch.uint8
    assert sensor['org_rgb'].shape == sensor['rgb'].shape
    assert tuple(sensor['roi_bboxes']) == ROIS
    for name, boxes in sensor['roi_bboxes'].items():
        seg = sensor['segmentation'][..., 0]
        visible = torch.isin(seg, env._segmentation_ids_by_roi[name])
        bins = visible.sum((1, 2))
        assert torch.equal((boxes[:, 2:] > boxes[:, :2]).all(1), bins > 0)
        visibility[name].extend(bins.cpu().tolist())
    return positions - EYE, error


def inspect_controller(env):
    arm = env.agent.controller.controllers['arm'].config
    grip = env.agent.controller.controllers['gripper'].config
    assert arm.use_delta and arm.use_target and arm.normalize_action
    assert not grip.use_delta and not grip.use_target and grip.normalize_action
    assert float(grip.lower) == 0 and abs(float(grip.upper) - 0.91) < 1e-6
    base_yaw = env.agent.robot.pose.to_transformation_matrix()[:, :3, :3].cpu().numpy()
    np.testing.assert_allclose(base_yaw, np.broadcast_to([[0, -1, 0], [1, 0, 0], [0, 0, 1]], base_yaw.shape), atol=1e-5)


def audit(out):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    kwargs = source_paths()
    evaluation = gym.make(ENV_ID, num_envs=EVAL_ENVS, reconfiguration_freq=0, obs_mode='rgb+segmentation',
                          sim_backend='physx_cuda', render_backend='sapien_cuda', **kwargs)
    env = gym.make(ENV_ID, num_envs=TRAIN_ENVS, reconfiguration_freq=0, obs_mode='rgb+segmentation',
                   sim_backend='physx_cuda', render_backend='sapien_cuda', **kwargs)
    base = env.unwrapped
    assert len(base._background_images) == 40670
    assert len(base._read_table_textures()) == 647
    action = torch.zeros((TRAIN_ENVS, 8), device=base.device)
    action[:, -1] = -1
    records, offsets, elevations = [], [], []
    visibility = {name: [] for name in ROIS}
    for index in range(8):
        eval_obs, _ = evaluation.reset(seed=SEED + 1000 + index, options={'reconfigure': True})
        inspect_camera(evaluation.unwrapped, eval_obs, {name: [] for name in ROIS})
        base.light_samples.clear()
        obs, info = env.reset(seed=SEED + index, options={'reconfigure': True})
        layout=dict(train=observe_reset(base,obs,index,"train"),eval=observe_reset(evaluation.unwrapped,eval_obs,index,"eval"))
        print_samples={'train':read_print_geometry(base),'eval':read_print_geometry(evaluation.unwrapped)}
        inspect_controller(base)
        fov = float(base._sensor_configs['base_camera'].fov)
        assert abs(fov - FOV) <= np.deg2rad(2) + 1e-6
        light_rows = base.light_samples[:]
        for ambient, direction, shadow, _, intensity in light_rows:
            elevation = float(np.rad2deg(np.arcsin(-direction[2])))
            assert 30 - 1e-6 <= elevation <= 90 + 1e-6
            assert 0.1 <= ambient[0] <= 0.5 and 1 <= intensity[0] <= 4 and 0.1 <= shadow <= 2
            elevations.append(elevation)
        material_rows = {key: materials(actor) for key, actor in
                         [('robot', base.agent.robot), ('table', base.table), ('small', base.remote), ('large', base.dock)]}
        texture_names = native_table_textures(base)
        geometries = native_dock_geometry(base)
        initial_visibility = {name: [] for name in ROIS}
        offset, error = inspect_camera(base, obs, initial_visibility)
        offsets.extend(offset.tolist())
        for name in ('remote', 'dock'):
            assert min(initial_visibility[name]) > 0, (name, initial_visibility[name])
        prev_camera=offset.copy()
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(action)
            assert torch.isfinite(reward).all()
            assert not bool(info['success'].any())
            positions, mismatch = inspect_camera(base, obs, visibility)
            assert np.all(np.linalg.norm(positions-prev_camera,axis=1)>1e-7)
            prev_camera=positions.copy()
            error = max(error, mismatch)
            offsets.extend(positions.tolist())
        torch.cuda.synchronize()
        records.append({'print_samples':print_samples,'layout': layout, 'fov_rad': fov, 'light': light_rows, 'native_material': material_rows, 'object_parameters': geometries,
                        'initial_visibility_pixels': initial_visibility, 'bg_examples': base.background_paths_last[:8],
                        'table_texture_names': texture_names,
                        'max_extrinsic_error': error, 'process_gpu_mib': gpu_readback_mib()})
        print('NATIVE_DR_REBUILD', index + 1, 'fov', fov, 'mib', records[-1]['process_gpu_mib'], flush=True)
        if (index + 1) % 2 == 0:
            dump(out, {'passed': False, 'rebuilds': records})
    verify_distribution(records)
    offsets = np.asarray(offsets)
    assert len(offsets) >= 256 and np.max(np.abs(offsets)) <= 0.0125 + 1e-5
    assert (offsets.min(0) < -0.012).all() and (offsets.max(0) > 0.012).all()
    assert len(elevations) >= 64 and len(set(x['fov_rad'] for x in records[:3])) == 3
    assert len({texture for row in records for texture in row['table_texture_names']}) > 1
    for key in ('robot', 'table', 'small', 'large'):
        assert len({json.dumps(row['native_material'][key]) for row in records[:3]}) == 3
    memory = np.array([row['process_gpu_mib'] for row in records[-4:]])
    assert np.all(memory > 0) and np.max(np.abs(np.diff(memory))) < 100 and np.ptp(memory) <= 256
    report = {'passed': True, 'bg_count': 40670, 'table_count': 647, 'nominal_k': nominal_k().tolist(),
              'calibrated_d435_raw_k': RAW_K.tolist(), 'raw_to_policy_crop_resize': CROP_RESIZE.tolist(),
              'real_128_crop_k': (CROP_RESIZE @ RAW_K).tolist(), 'camera_offset_frames': len(offsets),
              'camera_offset_min': offsets.min(0).tolist(), 'camera_offset_max': offsets.max(0).tolist(),
              'light_elevation_range_degrees': [min(elevations), max(elevations)], 'concurrent_env_counts': [TRAIN_ENVS, EVAL_ENVS],
              'visibility_pixel_min_max': {key: [min(x), max(x)] for key, x in visibility.items()}, 'rebuilds': records}
    assert all(row['print_samples'][split]['black']==0 for row in records for split in ('train','eval'))
    dump(out, report)
    env.close()
    evaluation.close()


def train(iterations):
    os.environ['DOCK_PHASE_READBACK']='1'
    args = ppo_rgb.PPOArgs()
    settings = dict(env_id=ENV_ID, exp_name='remote_dock_white_r6', seed=SEED, num_envs=TRAIN_ENVS, num_steps=128,
                    total_timesteps=TRAIN_ENVS * 128 * iterations, num_eval_envs=EVAL_ENVS, num_eval_steps=HORIZON,
                    capture_video=False, save_model=True, track=False, partial_reset=False, eval_partial_reset=False,
                    eval_freq=8, reconfiguration_freq=1, eval_reconfiguration_freq=1, learning_rate=3e-4,
                    anneal_lr=False, gamma=.99, gae_lambda=.95, clip_coef=.2, target_kl=.05,
                    ent_coef=0., vf_coef=.5, max_grad_norm=.5, update_epochs=4, num_minibatches=32,
                    net_type='4', use_attn=1, choice=10, z_detach=0, critic_use_pi=1, act_type=1,
                    search_entropy=1, tcl_weight=1., sigma=.2, tcl_choice=5,
                    reset_state_ratio=0., render_backend='sapien_cuda',
                    env_kwargs=dict(source_paths(), reward_mode='normalized_dense'))
    parent_weights=ROOT/'resume_r4.pt'
    parent_sha=json.loads((ROOT/'REWARD_CHANGE.json').read_text())['parent_checkpoint_sha256']
    assert hashlib.sha256(parent_weights.read_bytes()).hexdigest()==parent_sha
    settings['checkpoint']=str(parent_weights)
    # The verified task entries attach these legacy architecture fields at runtime.
    legacy = {'net_type', 'use_attn', 'choice', 'z_detach', 'critic_use_pi'}
    for key, value in settings.items():
        assert hasattr(args, key) or key in legacy, key
        setattr(args, key, value)
    dump(Path('TRAIN_CONFIG.json'), dict(settings, canonical_ppo_sha256=PPO_HASH, training_start='previous PPO final weights', parent_checkpoint_sha256=parent_sha,
                                         horizon=HORIZON, roi_keys=ROIS))
    counts = [0]
    handle = register_optimizer_step_post_hook(
        lambda opt, *_: counts.__setitem__(0, counts[0] + int(isinstance(opt, torch.optim.Adam))))
    original_logger = ppo_rgb.Logger.add_scalar
    metrics = {}

    def log(self, tag, value, step):
        original_logger(self, tag, value, step)
        if tag.startswith(('losses/', 'eval/')):
            # The original evaluator emits some metrics as CUDA scalars.
            scalar = value.detach().item() if torch.is_tensor(value) else float(value)
            if np.isfinite(scalar):
                if tag.startswith('eval/'):
                    with Path('EVAL_EVENTS.jsonl').open('a') as target:
                        target.write(json.dumps(dict(train_steps=int(step), metric=tag, value=scalar))+'\n')
                else:
                    metrics[tag] = scalar
        if tag == 'time/update_time':
            event = dict(steps=int(step), adam_updates_total=counts[0], metrics=metrics, time=time.time())
            with Path('TRAIN_HEALTH.jsonl').open('a') as out:
                out.write(json.dumps(event) + '\n')
            print('PAPER_PPO_UPDATE', json.dumps(event), flush=True)

    ppo_rgb.Logger.add_scalar = log
    try:
        ppo_rgb.train(args)
    finally:
        handle.remove()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['audit', 'train'])
    p.add_argument('--iterations', type=int, default=128)
    args = p.parse_args()
    prepare()
    out = Path('NATIVE_DR.json')
    if args.mode == 'audit':
        audit(out)
    else:
        if not out.is_file() or not json.loads(out.read_text())['passed']:
            raise RuntimeError('Native camera and domain-randomization audit has not passed')
        train(args.iterations)
