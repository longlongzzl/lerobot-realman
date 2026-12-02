"""Frozen paper actor evaluation with per-control-step cup task evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import gymnasium as gym
import numpy as np
import torch

from paper_entry import prepare, ppo_rgb
from site_runtime_entry import configure

SEEDS = (160401, 160402, 160403)
SIGNALS = ('pair', 'hold_steps', 'lift', 'height_m', 'depth_m', 'xy_error_m', 'upright',
           'seated', 'success', 'reach_m', 'table_contact', 'receiver_contact', 'cup_support_n')


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0] + 1) if hits.size else None


def summarize(trace):
    pair = trace['pair'].astype(bool)
    held = trace['hold_steps'] >= 3
    lifted = trace['lift'].astype(bool)
    entered = (trace['depth_m'] >= .020) & (trace['radial_gap_m'] >= 0) & (trace['upright'] > .60)
    after_lift = entered & np.maximum.accumulate(lifted)
    seated = trace['seated'].astype(bool)
    success = trace['success'].astype(bool)
    close = trace['reach_m'] < .025
    return dict(
        first_within_25mm=first(close), first_bilateral_contact=first(pair),
        first_sustained_grasp=first(held), first_held_lift=first(lifted),
        first_insert_geometry=first(entered), first_insert_after_lift=first(after_lift),
        first_released_seat=first(seated), first_stable_success=first(success),
        success_at_end=bool(success[-1]), longest_hold=int(trace['hold_steps'].max()),
        min_reach_m=float(trace['reach_m'].min()), max_height_m=float(trace['height_m'].max()),
        min_gripper_command=float(trace['gripper_command'].min()),
        max_gripper_command=float(trace['gripper_command'].max()),
        gripper_table_contact_steps=int(trace['table_contact'].sum()),
        gripper_receiver_contact_steps=int(trace['receiver_contact'].sum()),
        return_sum=float(trace['reward'].sum()),
    )


@torch.no_grad()
def evaluate(checkpoint, config_path, output, seeds=SEEDS):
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
    labels = (*SIGNALS, 'radial_gap_m', 'gripper_command', 'reward')
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    try:
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            obs, info = env.reset(seed=seed)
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
            clearance = (.040 * raw.cup_parameters['large_cup']['scale']
                         - .020 * raw.cup_parameters['small_cup']['scale'])
            steps = []
            for step in range(horizon):
                action = agent.get_action(obs, private_state=None, deterministic=True)
                obs, reward, _, truncated, info = env.step(action)
                steps.append(torch.stack([*(info[key].float() for key in SIGNALS),
                                          clearance - info['xy_error_m'],
                                          action[:, -1].clamp(-1, 1), reward], dim=-1))
            if not torch.as_tensor(truncated).all().item():
                raise RuntimeError('Evaluation horizon did not finish for all lanes')
            values = torch.stack(steps).cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError('Nonfinite evaluation trace')
            data.append(values)
            for lane in range(batch):
                episodes.append(dict(seed=seed, lane=lane, **summarize(dict(zip(labels, values[:, lane, :].T)))))
            print('CUP_EVAL_SEED_COMPLETE', seed, batch, horizon, flush=True)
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
    if 'SHORT_EVAL_INVOCATION' in globals():
        report['invocation'] = dict(SHORT_EVAL_INVOCATION)
    (output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('CUP_EVAL_DONE', json.dumps({k: v for k, v in report.items() if k != 'episode_metrics'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.config, args.output)
    if 'SHORT_EVAL_INVOCATION' not in globals():
        # Standalone child process only. The shared evaluator adapter must
        # regain control to validate and write its own receipt.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
