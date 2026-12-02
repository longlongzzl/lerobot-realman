"""Frozen paper actor evaluation with per-control-step dock task evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import gymnasium as gym
import numpy as np
import torch

from paper_entry import prepare, ppo_rgb
from site_runtime_entry import configure

SEEDS = (160401, 160402, 160403)
SIGNALS=('phase','stable_steps','success','reach_m','depth_m','side_grip','side_lift')

def summarize(trace):
    def first(mask):
        hits=np.flatnonzero(mask)
        return int(hits[0]+1) if hits.size else None
    side=trace['side_grip']>.5
    side3=np.r_[False,False,side[:-2]&side[1:-1]&side[2:]]
    return dict(side_grip_step=first(side3),side_lift_step=first((trace['side_lift']>.5)&np.maximum.accumulate(side3)),
                first_grasp=first(trace['phase']>=1),first_held_lift=first(trace['phase']>=2),
                first_insert=first(trace['phase']>=3),first_stable_seat=first(trace['phase']>=4),
                success_at_end=bool(trace['success'][-1]),min_reach_m=float(trace['reach_m'].min()))

def ffmpeg_program():
    system = shutil.which('ffmpeg')
    if system:
        return system
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def write_actor_video(frames, path):
    output = np.asarray(frames)
    if output.max() <= 1.1:
        output = output * 255
    output = output.clip(0, 255).astype(np.uint8)
    count, height, width, channels = output.shape
    assert count == 300 and channels == 3, output.shape
    cmd = [ffmpeg_program(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
           '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
           '-framerate', '20', '-i', 'pipe:0', '-vf', 'scale=960:640:flags=lanczos',
           '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-movflags', '+faststart',
           str(path)]
    subprocess.run(cmd, input=output.tobytes(), capture_output=True, check=True, timeout=90)


@torch.no_grad()
def evaluate(checkpoint, config_path, output, seeds=SEEDS, video_lane=None):
    cfg = json.loads(config_path.read_text())
    configure()
    prepare()
    assert torch.cuda.is_available()
    device = torch.device('cuda')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    batch, horizon = cfg['num_eval_envs'], cfg['num_eval_steps']
    env = gym.make(cfg['env_id'], num_envs=batch, reconfiguration_freq=cfg['eval_reconfiguration_freq'],
                   obs_mode='rgb+segmentation', sim_backend='physx_cuda',
                   render_backend=cfg['render_backend'], **cfg['env_kwargs'])
    env = ppo_rgb.Flatten_Multi_RGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = ppo_rgb.FlattenActionSpaceWrapper(env)
    raw = env.unwrapped
    agent = None
    data = []
    episodes = []
    frames = []
    assert video_lane is None or (len(seeds) == 1 and 0 <= video_lane < batch)
    labels = (*SIGNALS, 'gripper_command', 'reward')
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    try:
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            obs, info = env.reset(seed=seed)
            if video_lane is not None:
                from print_material_audit import geometry
                material_check=geometry(raw)
                assert material_check['white']==batch and material_check['black']==0
                p=raw.object_parameters['dock']
                rough=p['roughness'].detach().cpu().numpy()
                spec=p['specular'].detach().cpu().numpy()
                assert rough.min()>=.31999 and rough.max()<=.82001 and spec.min()>=.19999 and spec.max()<=.75001
            if agent is None:
                args = ppo_rgb.PPOArgs()
                rois = ppo_rgb._resolve_roi_keys(info, cfg['net_type'])
                assert tuple(rois) == tuple(cfg['roi_keys']), rois
                agent = ppo_rgb.Agent(
                    args.method, cfg['sigma'], env, sample_obs=obs, net_type=cfg['net_type'],
                    choice=cfg['choice'], tcl_choice=cfg['tcl_choice'], device=device,
                    z_detach=cfg['z_detach'], private_dim=ppo_rgb.get_infos(cfg['env_id'], info).shape[-1],
                    search_entropy=cfg['search_entropy'], act_type=cfg['act_type'],
                    critic_use_pi=cfg['critic_use_pi'], roi_keys=rois,
                ).to(device).eval()
                agent.load_state_dict(state, strict=True)
            steps = []
            for step in range(horizon):
                action = agent.get_action(obs, private_state=None, deterministic=True)
                obs, reward, _, truncated, info = env.step(action)
                if video_lane is not None:
                    frames.append(info['org_rgb_0'].detach().cpu().numpy().copy())
                steps.append(torch.stack([*(info[key].float() for key in SIGNALS),
                                          action[:, -1].clamp(-1, 1), reward], dim=-1))
            if not torch.as_tensor(truncated).all().item():
                raise RuntimeError('Evaluation horizon did not finish for all lanes')
            values = torch.stack(steps).cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError('Nonfinite evaluation trace')
            data.append(values)
            for lane in range(batch):
                episodes.append(dict(seed=seed, lane=lane, **summarize(dict(zip(labels, values[:, lane, :].T)))))
            print('DOCK_EVAL_SEED_COMPLETE', seed, batch, horizon, flush=True)
    finally:
        env.close()
    np.savez_compressed(output/'trace.npz', fields=np.asarray(labels), seeds=np.asarray(seeds), data=np.stack(data))
    milestones = {k: sum(row[k] is not None for row in episodes) for k in episodes[0] if k.startswith('first_')}
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  episodes=len(episodes), scene_seeds=list(seeds), max_episode_steps=horizon,
                  deterministic=True, optimizer_steps=0, training_steps=0, passed=True,
                  task=cfg['env_id'], task_version=cfg['env_id'], method='frozen paper PPO', seed=seeds[0],
                  evaluation_episodes=len(episodes), success_metric='success_at_end',
                  successes=sum(row['success_at_end'] for row in episodes),
                  counts=milestones | dict(success_at_end=sum(row['success_at_end'] for row in episodes)),
                  episode_metrics=episodes)
    report['side_counts']={k:sum(e[k] is not None for e in episodes) for k in ('side_grip_step','side_lift_step')}
    if video_lane is not None:
        clip = output/'dock_policy_rollout.mp4'
        def reached(e):
            return tuple(e[k] is not None for k in ('first_stable_seat','first_insert','side_lift_step','first_held_lift','side_grip_step')) + (-e['min_reach_m'],)
        video_lane=max(range(batch),key=lambda i:reached(episodes[i]))
        alternatives=[i for i in range(batch) if i!=video_lane]
        surface_order=sorted(alternatives,key=lambda i: (1-rough[i])*spec[i])
        lanes=[video_lane,surface_order[0],surface_order[-1]]
        def panels(frame):
            main,matte,glossy=frame[lanes]
            return np.concatenate((main.repeat(2,0).repeat(2,1),np.concatenate((matte,glossy),axis=0)),axis=1)
        write_actor_video([panels(frame) for frame in frames],clip)
        materials=[dict(lane=i,roughness=float(rough[i]),specular=float(spec[i]),episode=episodes[i]) for i in lanes]
        report['video'] = dict(file=clip.name, control_fps=20, frames=len(frames), lane=video_lane,
                               scene_seed=seeds[0], sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
                               episode=episodes[video_lane],panels=materials,material_check=material_check,camera='raw calibrated RGB before pixel augmentation')
    if 'SHORT_EVAL_INVOCATION' in globals():
        report['invocation'] = dict(SHORT_EVAL_INVOCATION)
    (output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('DOCK_EVAL_DONE', json.dumps({k: v for k, v in report.items() if k != 'episode_metrics'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scene-seed', type=int)
    parser.add_argument('--video-lane', type=int)
    args = parser.parse_args()
    seeds = SEEDS if args.scene_seed is None else (args.scene_seed,)
    evaluate(args.checkpoint, args.config, args.output, seeds, args.video_lane)
    if 'SHORT_EVAL_INVOCATION' not in globals():
        # Standalone child process only. The shared evaluator adapter must
        # regain control to validate and write its own receipt.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
