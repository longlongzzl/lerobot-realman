"""Registration, runtime checks and telemetry around UNMODIFIED RGB PPO."""
import os
import sys
import json
import runpy
import time
from pathlib import Path
import gymnasium as gym
import torch
import mani_skill
import task
from benchmark_trace import BenchmarkTrace, SCENE_SEEDS
from reflong_retry_tracker import RetryTracker
assert '--ppo.evaluate' not in sys.argv
assert not any('checkpoint' in arg.lower() for arg in sys.argv[1:])

def forbid_model_load(*args, **kwargs):
    raise RuntimeError('Fresh Pick grasp training forbids checkpoint inputs')
torch.load = forbid_model_load
from mani_skill.vector.wrappers import gymnasium as vm

HERE = Path(__file__).resolve().parent
assert Path(mani_skill.__file__).resolve().is_relative_to(HERE / 'runtime')
original_make = gym.make
original_infos = vm.get_infos
vm.get_infos = lambda id, info: original_infos('RM75StackCube-v1' if id == 'RM75PickCubeFleet8-v1' else id, info)
EVAL_ENVS = int(os.environ['FLEET_EVAL_ENVS'])
EVAL_SEED = int(os.environ.get('FLEET_EVAL_SEED', '20261010'))
EVAL_FREQ = int(os.environ['FLEET_EVAL_FREQ'])
PHASE = os.environ['FLEET_PHASE']


def make(id, *a, **kw):
    env = original_make('RM75PickCubeFleet8-v1' if id == 'RM75StackCube-v1' else id, *a, **kw)
    if id != 'RM75StackCube-v1':
        return env
    u = env.unwrapped
    def assert_controller():
        g = u.agent.controller.controllers['gripper']
        arm = u.agent.controller.controllers['arm']
        assert g.config.use_delta == (task.CONTROL == 'delta') and not g.config.use_target
        assert arm.config.use_delta and arm.config.use_target
        assert u.control_freq == 20
        if task.CONTROL == 'absolute':
            assert g.config.lower == 0. and g.config.upper == .91
        return g
    g = assert_controller()
    print('FLEET_CONTROLLER_VERIFIED', task.CONTROL, task.REWARD, u.num_envs, str(g.config), flush=True)
    if u.num_envs != EVAL_ENVS:
        return env
    trace = BenchmarkTrace(u, HERE / "GRASP_BENCHMARK.jsonl")
    tracker = RetryTracker(u.num_envs, u.device)
    original_reset = env.reset
    def reset(**kwargs):
        seed = kwargs.get('seed')
        trace.reset(seed if seed in SCENE_SEEDS else EVAL_SEED)
        kwargs['seed'] = trace.seed
        result = original_reset(**kwargs)
        assert_controller()
        tracker.reset(slice(None))
        assert torch.allclose(u._q_home, u.agent.robot.get_qpos()[:, :7], rtol=0, atol=2e-5)
        return result
    env.reset = reset
    original_step = env.step
    count = 0
    ever = {}
    metrics = {}
    def step(action):
        nonlocal count, ever, metrics
        out = original_step(action)
        info = out[-1]
        count += 1
        current_g = u.agent.controller.controllers['gripper']
        closed = (current_g.qpos[:, current_g.control_joint_indices].flatten() / .91).clamp(0, 1)
        center = (u.agent.finger1_pad.pose.p + u.agent.finger2_pad.pose.p) * .5
        left = u.scene.get_pairwise_contact_forces(u.agent.finger1_link, u.cube_a).norm(dim=-1)
        right = u.scene.get_pairwise_contact_forces(u.agent.finger2_link, u.cube_a).norm(dim=-1)
        height = u.cube_a.pose.p[:, 2] - u.cube_half_sizes
        distance = (center - u.cube_a.pose.p).norm(dim=-1)
        historic = tracker.update(u._elapsed_steps, closed, left, right, height, distance,
                                  info['grasp_bilateral_contact'], info['touching_table'], info['lift_ever'])
        info.update({name: value for name, value in historic.items() if name.startswith('verified_')})
        trace.step(info)
        keys = ('retry_failed_close', 'retry_opened', 'retry_regrasped', 'grasp_ever', 'lift_ever', 'current_lift_hold', 'verified_failed', 'verified_opened', 'verified_regrasped', 'verified_recovered', 'home_success_ever', 'home_current')
        for k in keys:
            ever[k] = ever.get(k, torch.zeros_like(info[k])) | info[k]
        # Reset can replace controller objects; always read the current one.
        current_g = u.agent.controller.controllers['gripper']
        q = current_g.qpos[:, current_g.control_joint_indices].flatten() / .91
        vals = {'action': action[:, -1], 'close_saturated': (action[:, -1] >= 1).float(),
                'open_command': (action[:, -1] < -.5).float(), 'closed_fraction': q,
                'pair': info['grasp_bilateral_contact'].float(),
                'home_active': info['home_stable_grasp'].float(),
                'home_reward_raw': info['home_reward'],
                'home_toward_fraction': (info['home_progress'] > 1e-5).float(),
                'home_away_fraction': (info['home_progress'] < -1e-5).float(),
                'mean_abs_home_progress_rad': info['home_progress'].abs(),
                'touch_table': info['touching_table'].float(),
                'tcp_distance': torch.linalg.norm(u.agent.tcp.pose.p - u.cube_a.pose.p, dim=-1)}
        for k, v in vals.items():
            metrics[k] = metrics.get(k, torch.zeros((), device=u.device)) + v.float().mean()
        if count % 320 == 0:
            nfailed = int(ever['retry_failed_close'].sum())
            nopened = int(ever['retry_opened'].sum())
            row = {'control': task.CONTROL, 'reward': task.REWARD, 'phase': PHASE,
                   'evaluation': count // 320, 'n': u.num_envs, 'seed': trace.seed,
                   'checkpoint_iteration': None if trace.seed in SCENE_SEEDS else (count // 320 - 1) * EVAL_FREQ + 1,
                   'ever': {k: int(v.sum()) for k, v in ever.items()},
                   'at_end': {k: int(info[k].sum()) for k in keys},
                   'mean': {k: float(v / 320) for k, v in metrics.items()},
                   'reopen_given_failed': nopened / nfailed if nfailed else None,
                   'regrasp_given_reopened': int(ever['retry_regrasped'].sum()) / nopened if nopened else None,
                   'time_unix': time.time()}
            with Path(os.environ['FLEET_METRICS']).open('a') as f:
                f.write(json.dumps(row) + '\n')
            print('FLEET_EVALUATION', json.dumps(row), flush=True)
            ever, metrics = {}, {}
        return out
    env.step = step
    return env


gym.make = make
if PHASE != 'heldout':
    assert not any(a.startswith('--ppo.checkpoint') for a in sys.argv)
runpy.run_module('lerobot_sim2real.scripts.train_ppo_rgb', run_name='__main__')
print('FLEET_PPO_RETURNED_SUCCESSFULLY', PHASE, task.CONTROL, task.REWARD, flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
