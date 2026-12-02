"""Evaluate the final absolute-gripper trial and its starting weights on fixed seeds."""
import hashlib

from stack_grasp_reward import CAPTURE_MID_M
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'evaluation'
NUM_ENVS = 32
HORIZON = 320
CONFIGS = {'normal': range(41001, 41009), 'empty': range(42001, 42009)}
CONTRACT = 'short-evaluation-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def first_step(buffer, condition, step):
    buffer[condition & (buffer == 0)] = step


def run_episode(torch, agent, env, info, obs, mode):
    device = env.unwrapped.device
    start_fingers = info['episode_gripper_qpos']
    minimum_fingers = start_fingers.clone()
    metrics = ('opened', 'fully_open', 'grasped', 'held_5', 'reopened_and_held_5',
               'reopened_grasp_and_lift', 'grasp_and_lift', 'stable_released_stack', 'stack_home',
               'bilateral_hold_3', 'bilateral_hold_5', 'bilateral_lift_hold_10', 'reached_capture_22mm',
               'asked_to_close_at_capture')
    first = {name: torch.zeros(NUM_ENVS, dtype=torch.long, device=device) for name in metrics}
    count_held = torch.zeros_like(first['held_5'])
    grasp_streak = torch.zeros_like(count_held)
    lift_streak = torch.zeros_like(count_held)
    closest_stacked_home = torch.full((NUM_ENVS,), torch.inf, device=device)
    peak_held_clearance = torch.zeros(NUM_ENVS, device=device)
    closest_pad = info['grasp_pad_distance'].clone()
    full_open_commands = torch.zeros((),device=device,dtype=torch.long)
    full_closed_commands = torch.zeros_like(full_open_commands)
    total_capture_controls = torch.zeros_like(full_open_commands)
    raw_gripper_sum = torch.zeros((),device=device)
    raw_near_sum = torch.zeros_like(raw_gripper_sum)
    for step in range(1, HORIZON + 1):
        stop = Path(os.environ.get('OURS_STOP_FILE', str(ROOT/'stop_request.json')))
        if stop.exists():
            raise RuntimeError('evaluation interrupted by the dispatcher resource guard')
        with torch.no_grad():
            action = agent.get_action(obs, None, deterministic=True)
        assert bool(torch.isfinite(action).all()), ('non-finite policy action', step)
        raw_gripper = action[:,-1]
        in_capture = (info['grasp_pad_distance'] <= CAPTURE_MID_M) & ~info['touching_table']
        full_open_commands += (raw_gripper <= -1).sum()
        full_closed_commands += (raw_gripper >= 1).sum()
        raw_gripper_sum += raw_gripper.sum()
        raw_near_sum += torch.where(in_capture,raw_gripper,0).sum()
        total_capture_controls += in_capture.sum()
        first_step(first['reached_capture_22mm'], in_capture, step)
        first_step(first['asked_to_close_at_capture'], in_capture & (raw_gripper > 0), step)
        obs, _, terminated, truncated, info = env.step(action)
        closest_pad = torch.minimum(closest_pad,info['grasp_pad_distance'])
        assert not bool(terminated.any())
        assert bool((truncated == (step == HORIZON)).all()), ('unexpected truncation', step)
        fingers = info['episode_gripper_qpos']
        minimum_fingers = torch.minimum(minimum_fingers, fingers)
        grasped = info['is_cubeA_grasped']
        lifted = grasped & info['is_cubeA_lifted']
        if 'episode_cube_clearance' in info:
            height = info['episode_cube_clearance']
            peak_held_clearance = torch.maximum(peak_held_clearance, torch.where(grasped, height, 0))
        stack = info['placed_after_release'] & info['cubeA_is_stable']
        count_held = torch.where(grasped, count_held + 1, 0)
        first_step(first['grasped'], grasped, step)
        first_step(first['held_5'], count_held >= 5, step)
        first_step(first['grasp_and_lift'], lifted, step)
        from lift_geometry import bottom_clearance
        bilateral = info['grasp_bilateral_contact']
        cube = env.unwrapped.cube_a
        clearance = bottom_clearance(cube.pose, env.unwrapped.cube_half_sizes)
        grasp_streak = torch.where(bilateral, grasp_streak + 1, 0)
        lift_streak = torch.where(bilateral & (clearance >= .04), lift_streak + 1, 0)
        first_step(first['bilateral_hold_3'], grasp_streak >= 3, step)
        first_step(first['bilateral_hold_5'], grasp_streak >= 5, step)
        first_step(first['bilateral_lift_hold_10'], lift_streak >= 10, step)
        first_step(first['stable_released_stack'], stack, step)
        first_step(first['stack_home'], info['success'], step)
        closest_stacked_home = torch.where(
            stack, torch.minimum(closest_stacked_home, info['home_actual_l2']), closest_stacked_home)
        if mode == 'empty':
            # Count a physical reopening before the confirmed grip, with a >20%
            # decrease in closure in both fingers and no grip on the opening step.
            opened = ((start_fingers - fingers) >= .91 * .20).all(-1) & ~grasped
            first_step(first['opened'], opened, step)
            first_step(first['fully_open'], (fingers <= .91 * .20).all(-1) & ~grasped, step)
            after_open = (first['opened'] > 0) & (first['opened'] < step)
            first_step(first['reopened_and_held_5'], after_open & (count_held >= 5), step)
            first_step(first['reopened_grasp_and_lift'], after_open & lifted & (count_held >= 5), step)
    assert bool((info['episode']['episode_len'] == HORIZON).all())
    result = {name: int((value > 0).sum()) for name, value in first.items()}
    result.update(grasp_held_5_by_step50=int(((first['held_5'] > 0) & (first['held_5'] <= 50)).sum()),
                  stack_home_end=int(info['success'].sum()),
                  stable_released_stack_end=int(stack.sum()), episodes=NUM_ENVS,
                  bilateral_grasp_end=int(info['grasp_bilateral_contact'].sum()),
                  raw_full_open_commands=int(full_open_commands),raw_full_closed_commands=int(full_closed_commands),
                  capture_controls=int(total_capture_controls),
                  bilateral_lift_hold_10_end=int((lift_streak>=10).sum()))
    result.update({f'held_at_least_{cm}cm': int((peak_held_clearance >= cm/100).sum())
                   for cm in (1,2,3,4)})
    details = dict(first_control_step={name: value.tolist() for name, value in first.items()},
                   initial_finger_qpos=start_fingers.tolist(),
                   minimum_finger_qpos=minimum_fingers.tolist(),
                   minimum_pad_distance_m=closest_pad.tolist(),
                   raw_gripper_mean=float(raw_gripper_sum/(NUM_ENVS*HORIZON)),
                   raw_gripper_mean_in_capture=float(raw_near_sum/total_capture_controls) if total_capture_controls else None,
                   peak_held_clearance_m=peak_held_clearance.tolist(),
                   final_stack_home=info['success'].tolist(),
                   final_stable_released_stack=stack.tolist(),
                   closest_home_while_stacked=[x if x < float('inf') else None
                                               for x in closest_stacked_home.tolist()])
    return result, details


def reset_seed(torch, np, env, mode, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.unwrapped._new_curriculum = mode == 'empty'
    env.unwrapped._evaluation_empty_only = mode == 'empty'
    obs, info = env.reset(seed=seed, options={'reconfigure': True})
    assert bool((info['curriculum_start_kind'] == (1 if mode == 'empty' else 0)).all())
    if mode == 'empty':
        assert bool((info['episode_gripper_qpos'] >= .91 * .90).all())
        assert not bool((info['is_cubeA_grasped'] | info['robot_touching_cubeA']).any())
    assert not bool(info['success'].any())
    physical = torch.cat([info[k] for k in
                          ('cubeA_pose', 'cubeB_pose', 'tcp_pose', 'episode_arm_qpos',
                           'episode_gripper_qpos')], dim=-1).cpu()
    rgb_hash = hashlib.sha256(obs['rgb_0'].contiguous().cpu().numpy().tobytes()).hexdigest()
    return obs, info, physical, rgb_hash

