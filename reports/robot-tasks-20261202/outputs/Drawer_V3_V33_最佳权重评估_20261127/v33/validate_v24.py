"""Validate V24's one-time success reward, contacts, and full-horizon replay."""
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

project = pathlib.Path('/myhome/lpy/lerobot-sim2real')
stage = project / '.codex_stage/drawer_v24_success_event'
sys.path.insert(0, str(stage))
rows = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu',
     '--format=csv,noheader,nounits'], text=True)
free = [row for row in [[int(x.strip()) for x in line.split(',')]
        for line in rows.splitlines()] if row[2] < 500 and row[3] < 10 and row[1] > 20000]
assert free, 'No idle GPU; do not disturb other work'
gpu = free[0][0]
os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
os.environ['OMP_NUM_THREADS'] = '4'

import gymnasium as gym
import numpy as np
import torch

torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.18)
from drawer_v24_env import RM75OpenUpperDrawerV24Env as V24
from drawer_ppo_v24 import Agent, PPOArgs, get_infos
from drawer_ppo_impl_v24 import Flatten_Multi_RGBDObservationWrapper, ManiSkillVectorEnv


def emit(name, value):
    print(json.dumps({'kind': 'text', 'name': name,
                      'data': json.dumps(value, indent=2)}), flush=True)


def saved_state(env):
    return (env.best_drawer_extension.clone(), env._grasp_bonus_paid.clone(),
            env._success_bonus_paid.clone())


def restore_state(env, state):
    env.best_drawer_extension.copy_(state[0])
    env._grasp_bonus_paid.copy_(state[1])
    env._success_bonus_paid.copy_(state[2])


for key in ('wrist_posture_penalty', 'wrist_posture_bonus'):
    for value in (-1., 1., float('nan'), float('inf')):
        try:
            V24.__init__(None, **{key: value})
        except ValueError:
            pass
        else:
            raise AssertionError('V24 must keep every posture weight at zero')

N = 32
random.seed(1); np.random.seed(1); torch.manual_seed(1)
cfg = json.loads((stage / 'drawer_env_config.json').read_text())
cfg['background_images_dir'] = str(project / '.codex_stage/drawer_v9/backgrounds')
env = gym.make('RM75OpenUpperDrawer-v24', num_envs=N,
    obs_mode='rgb+segmentation', reward_mode='normalized_dense',
    control_mode='pd_joint_target_delta_pos', sim_backend='physx_cuda',
    render_mode='all', reconfiguration_freq=0, **cfg)
b = env.unwrapped
obs, info = env.reset(seed=1)
assert list(b._roi_registry) == ['gripper', 'handle']
assert get_infos('RM75OpenUpperDrawer-v24', info).shape == (N, 9)
assert not PPOArgs().partial_reset and not PPOArgs().eval_partial_reset
assert b.contact_penalty_raw == 24 and b.wrist_posture_penalty == 0 and b.wrist_posture_bonus == 0
fingers = {link.name for link in b.gripper_links}
posts = {b.left_handle_post.name, b.right_handle_post.name}
assert not any(robot.name in fingers and target.name in posts for _, robot, target in b._strict_pairs)

# Contact detection is ORed over physics substeps, charged once, and never resets.
zero = torch.zeros((N, 8), device=b.device)
idx = torch.arange(N, device=b.device)
synthetic = torch.stack([(idx % 8 & (1 << bit)) != 0 for bit in range(3)])
real_query = b._read_forbidden_contact_events
calls = [0]
def transient():
    calls[0] += 1
    return synthetic if calls[0] == 1 else torch.zeros_like(synthetic)
b._read_forbidden_contact_events = transient
obs, reward, terminated, truncated, info = env.step(zero)
assert calls[0] == b._sim_steps_per_control and not terminated.any() and not truncated.any()
assert torch.equal(info['forbidden_contact'], synthetic.any(0))
assert torch.equal(info['forbidden_contact_penalty_raw'], 24 * synthetic.any(0).float())
assert torch.allclose(reward, (info['reward_v1_raw'] + info['reward_collision_penalty']) / 12, atol=1e-6)
b._read_forbidden_contact_events = lambda: torch.zeros_like(synthetic)
obs, reward, terminated, truncated, info = env.step(zero)
assert (b.elapsed_steps == 2).all() and not terminated.any() and not truncated.any()
assert not info['forbidden_contact'].any() and info['forbidden_contact_penalty_raw'].sum() == 0
assert torch.equal(info['forbidden_contact_once'], synthetic.any(0))

# Direct reward regression: success pays once; a contact cannot be refunded by
# staying successful. Restore native state between independent synthetic cases.
base = saved_state(b)
sample = dict(info)
sample['handle_grasped'] = torch.ones(N, dtype=torch.bool, device=b.device)
sample['success'] = torch.ones(N, dtype=torch.bool, device=b.device)
sample['forbidden_contact'] = torch.zeros(N, dtype=torch.bool, device=b.device)
sample['arm_contact_this_step'] = torch.zeros(N, dtype=torch.bool, device=b.device)
b._success_bonus_paid.fill_(False)
first = V24.compute_dense_reward(b, obs, zero, sample).clone()
first_info = {key: value.clone() for key, value in sample.items()
              if key in ('success_event', 'reward_success_event_raw', 'reward_v1_raw')}
second_sample = dict(sample)
second = V24.compute_dense_reward(b, obs, zero, second_sample).clone()
assert torch.equal(first, torch.full_like(first, 12.))
assert first_info['success_event'].all() and (first_info['reward_success_event_raw'] == 12).all()
assert torch.equal(second, torch.zeros_like(second)) and not second_sample['success_event'].any()

restore_state(b, base)
contact_event = dict(sample)
contact_event['forbidden_contact'] = torch.ones(N, dtype=torch.bool, device=b.device)
contact_event['arm_contact_this_step'] = contact_event['forbidden_contact']
b._success_bonus_paid.fill_(False)
contact_first = V24.compute_dense_reward(b, obs, zero, contact_event).clone()
contact_second = V24.compute_dense_reward(b, obs, zero, dict(contact_event)).clone()
assert torch.equal(contact_first, torch.full_like(contact_first, -12.))
assert torch.equal(contact_second, torch.full_like(contact_second, -24.))

# A collision before a clean eventual success does not block the success event,
# but it remains a full -24 return deficit after all later success frames.
restore_state(b, base)
pre = dict(info)
pre['success'] = torch.zeros(N, dtype=torch.bool, device=b.device)
pre['handle_grasped'] = torch.zeros(N, dtype=torch.bool, device=b.device)
pre['forbidden_contact'] = torch.zeros(N, dtype=torch.bool, device=b.device)
pre['arm_contact_this_step'] = torch.zeros(N, dtype=torch.bool, device=b.device)
clean_pre = V24.compute_dense_reward(b, obs, zero, pre).clone()
restore_state(b, base)
bad_pre = dict(pre)
bad_pre['forbidden_contact'] = torch.ones(N, dtype=torch.bool, device=b.device)
bad_pre['arm_contact_this_step'] = bad_pre['forbidden_contact']
contact_pre = V24.compute_dense_reward(b, obs, zero, bad_pre).clone()
assert torch.equal(contact_pre - clean_pre, torch.full_like(clean_pre, -24.))
later_success = dict(sample)
later_success['forbidden_contact'] = torch.zeros(N, dtype=torch.bool, device=b.device)
later_success['arm_contact_this_step'] = torch.zeros(N, dtype=torch.bool, device=b.device)
later_event = V24.compute_dense_reward(b, obs, zero, later_success).clone()
later_repeat = V24.compute_dense_reward(b, obs, zero, dict(later_success)).clone()
assert torch.equal(later_event, torch.full_like(later_event, 12.))
assert torch.equal(later_repeat, torch.zeros_like(later_repeat))
assert torch.equal((contact_pre + later_event + later_repeat) -
                   (clean_pre + later_event + later_repeat), torch.full_like(clean_pre, -24.))
restore_state(b, base)

# V24 must overwrite any inherited posture diagnostic values, even poisoned ones.
poisoned = dict(info)
poisoned['success'] = torch.zeros(N, dtype=torch.bool, device=b.device)
poisoned['handle_grasped'] = torch.zeros(N, dtype=torch.bool, device=b.device)
poisoned['forbidden_contact'] = synthetic.any(0)
poisoned['arm_contact_this_step'] = synthetic[0]
poisoned['wrist_posture_penalty_raw'] = torch.full((N,), float('nan'), device=b.device)
poisoned['wrist_posture_bonus_raw'] = torch.full((N,), float('nan'), device=b.device)
poisoned_reward = V24.compute_dense_reward(b, obs, zero, poisoned)
assert torch.isfinite(poisoned_reward).all()
assert (poisoned['reward_wrist_posture'] == 0).all()
assert (poisoned['wrist_posture_penalty_raw'] == 0).all()
assert (poisoned['wrist_posture_bonus_raw'] == 0).all()
restore_state(b, base)
b._read_forbidden_contact_events = real_query
obs, info = env.reset(seed=1)
assert not info['forbidden_contact_once'].any() and not b._success_bonus_paid.any()
emit('success_event_reward_regression.json', dict(
    passed=True, collision_combinations=8, transient_substep_contact_detected=True,
    collision_never_terminates=True, green_posts_allowed=True,
    first_clean_success_raw=12., repeated_clean_success_raw=0.,
    first_contact_success_raw=-12., repeated_contact_success_raw=-24.,
    contact_before_success_still_has_event=True,
    collision_deficit_after_all_later_success_frames_raw=-24.,
    historical_contact_never_cancels_success=True,
    posture_reward_zero_even_when_poisoned=True))

# Frozen V18 policy is only a deterministic reward replay, never a learned V24 result.
env = Flatten_Multi_RGBDObservationWrapper(env, rgb=True, depth=False, state=True)
env = ManiSkillVectorEnv(env, N, ignore_terminations=True, record_metrics=True)
obs, info = env.reset(seed=1)
args = PPOArgs()
agent = Agent(args.method, args.sigma, env, sample_obs=obs, net_type='4', choice=10,
    tcl_choice=args.tcl_choice, device=torch.device('cuda'), z_detach=0,
    private_dim=9, search_entropy=args.search_entropy, act_type=1, critic_use_pi=1,
    roi_keys=['gripper', 'handle']).to('cuda')
with torch.no_grad():
    agent.get_action_and_value(obs, private_obs=get_infos('RM75OpenUpperDrawer-v24', info), alpha=0.)
checkpoint = project / 'runs/OpenUpperDrawer_v18_outward_wrist_gpu3_1/final_ckpt.pt'
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert digest == 'd0c238701719a260287a88b8bbaacc7ef5ba674c78b95302c656747baa1346ef'
agent.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True), strict=True)
agent.eval()

events = torch.zeros(N, dtype=torch.int64, device=b.device)
contact_frames = 0; final_events = 0; max_error = 0.
totals = {key: 0. for key in ('v1_repeated', 'v24_task', 'v24_final', 'collision', 'success_event', 'repeat_removed')}
started = time.monotonic()
for step in range(120):
    with torch.no_grad():
        action = agent.get_action(obs, private_state=get_infos('RM75OpenUpperDrawer-v24', info), deterministic=True, alpha=1.)
        obs, reward, terminated, truncated, info = env.step(action)
    measured = info.get('final_info', info)
    expected = (measured['reward_v1_raw'] + measured['reward_collision_penalty']) / 12
    error = float((reward - expected).abs().max())
    max_error = max(max_error, error)
    assert error < 1e-6 and torch.isfinite(reward).all() and torch.isfinite(b.agent.robot.qpos).all()
    assert not terminated.any() and torch.equal(measured['forbidden_contact_penalty_raw'], 24 * measured['forbidden_contact'].float())
    assert (measured['reward_wrist_posture'] == 0).all()
    events += measured['success_event'].to(torch.int64)
    assert (events <= 1).all()
    values = dict(v1_repeated=measured['reward_v1_repeated_raw'], v24_task=measured['reward_v1_raw'],
        v24_final=measured['reward_v24_final_raw'], collision=measured['reward_collision_penalty'],
        success_event=measured['reward_success_event_raw'], repeat_removed=measured['reward_success_repeat_removed'])
    for key, value in values.items():
        totals[key] += float(value.sum())
    contact_frames += int(measured['forbidden_contact'].sum())
    if step < 119:
        assert not truncated.any() and 'final_info' not in info and (b.elapsed_steps == step + 1).all()
    else:
        assert truncated.all() and info['_final_info'].all()
        assert (measured['episode']['episode_len'] == 120).all() and (b.elapsed_steps == 0).all()
        final_events += int(info['_final_info'].sum())
    if step % 40 == 0:
        print('V24_FULL_EPISODE_REPLAY', step, flush=True)

counts = {key: int(measured[key].sum()) for key in (
    'success_once', 'handle_grasped_once', 'forbidden_contact_once',
    'arm_contact_once', 'crossbar_contact_once', 'gripper_body_contact_once',
    'collision_free_success_once', 'success_event_once')}
assert final_events == N and int(events.sum()) == counts['success_event_once']
assert counts['success_once'] >= 8 and counts['handle_grasped_once'] >= 16, counts
summary = dict(passed=True, gpu=gpu, checkpoint=str(checkpoint), checkpoint_sha256=digest,
    seed=1, envs=N, steps=120, strict_checkpoint_load=True, all_finite=True,
    episode_counts=counts, success_event_count=int(events.sum()), all_episode_lengths=120,
    early_resets=0, horizon_resets=final_events, contact_frame_fraction=contact_frames/(N*120),
    success_event_at_most_once_per_episode=True, posture_reward_zero_at_every_step=True,
    reward_identity_max_error=max_error, mean_raw_per_step={key: value/(N*120) for key, value in totals.items()},
    repeated_success_subsidy_removed_raw=-totals['repeat_removed'], seconds=time.monotonic()-started,
    training_started=False, note='Frozen V18 final policy and paired V24 reward replay, NOT learned V24 results.')
emit('validation_v24.json', summary)
print('V24_VALIDATION_PASSED', json.dumps(summary), flush=True)
env.close(); sys.stdout.flush(); os._exit(0)
