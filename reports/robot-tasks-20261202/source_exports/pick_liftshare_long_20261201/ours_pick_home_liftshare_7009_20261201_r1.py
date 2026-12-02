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
parent_args = [value for value in sys.argv[1:] if value.startswith('--ppo.checkpoint=')]
assert parent_args == ['--ppo.checkpoint=' + str(Path(__file__).resolve().parent / 'parent_model.pt')]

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


class _CarryEvalMetrics:
    """O(lanes) resident state; no model calls, RNG, env stepping or training-path sampling."""

    def reset(self, u):
        import torch
        self.tick = 0
        self.q_home = u._q_home.detach().clone()
        pose = u.cube_a.pose
        self.cube0 = torch.cat((pose.p.detach(), pose.q.detach()), dim=-1).clone()
        self.half = u.cube_half_sizes.detach().clone()
        self.steps = {k: torch.zeros(u.num_envs, device=u.device, dtype=torch.int32)
                      for k in ("native_stable", "strict_lift", "net_clear_break",
                                "resupport", "unstable_after_lift", "strict_home")}
        self.first_e = {k: torch.zeros_like(self.q_home[:, 0]) for k in ("native_stable", "strict_lift")}
        self.clear_run = torch.zeros_like(self.steps["strict_lift"])
        self.home_run = torch.zeros_like(self.clear_run)
        self.wrong_tick = torch.zeros_like(self.clear_run, dtype=torch.bool)

    def observe(self, tick, u, info):
        import torch
        if tick == self.tick:
            return
        if tick != self.tick + 1:
            raise ValueError("Noncontiguous return-metric sampling")
        self.tick = tick
        # u._elapsed_steps was checked against the wrapper clock at summary time.
        self.wrong_tick |= (u._elapsed_steps != tick)
        pose = u.cube_a.pose
        w, x, y, z = pose.q.detach().unbind(-1)
        vertical = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=-1)
        bottom = pose.p.detach()[:,2] - self.half*vertical.abs().sum(dim=-1)
        force = u.scene.get_pairwise_contact_forces(u.cube_a, u.table_scene.table).detach().norm(dim=-1)
        stable = info["home_stable_grasp"].detach().bool()
        clear = stable & (force < .05) & (bottom > .04)
        self.clear_run = torch.where(clear, self.clear_run + 1, 0)
        lifted = self.clear_run >= 10
        e = (u.agent.robot.get_qpos().detach()[:, :7] - self.q_home).norm(dim=-1)
        speed = u.agent.robot.get_qvel().detach()[:, :7].abs().amax(dim=-1)
        self.home_run = torch.where(lifted & (e < .20) & (speed < .20), self.home_run + 1, 0)
        home = self.home_run >= 10
        # A first later single-frame lapse invalidates uninterrupted clearance. Log contact separately.
        was_lifted = self.steps["strict_lift"] > 0
        conditions = {"native_stable":stable, "strict_lift":lifted, "strict_home":home,
                      "net_clear_break":was_lifted & ~clear, "resupport":was_lifted & (force >= .05),
                      "unstable_after_lift":was_lifted & ~stable}
        for name, condition in conditions.items():
            seen = self.steps[name]
            first = condition & (seen == 0)
            self.steps[name] = torch.where(first, tick, seen)
            if name in self.first_e:
                self.first_e[name] = torch.where(first, e, self.first_e[name])
        self.end_e = e
        self.end_clear = clear

    def summary(self, u, info, row):
        import torch
        if self.tick != 320 or self.wrong_tick.any().item():
            raise ValueError("Formal episode has invalid timing for return metrics")
        if not torch.equal(self.q_home, u._q_home):
            raise ValueError("Episode HOME target changed between reset and last native action")
        def host(v):
            return v.detach().cpu().tolist()
        steps = {k:host(v) for k,v in self.steps.items()}
        err = {k:host(v) for k,v in self.first_e.items()}
        native_home = host(info["home_current"])
        native_ever_home = host(info["home_success_ever"])
        native_held = host(info["home_held_lift"])
        held = host(self.clear_run >= 10)
        strict = host(self.home_run >= 10)
        end_error = host(self.end_e)
        q0, cube0, half = host(self.q_home), host(self.cube0), host(self.half)
        lanes = []
        for i in range(len(held)):
            s = {k:(v[i] or None) for k,v in steps.items()}
            first_grasp_e = err["native_stable"][i] if s["native_stable"] is not None else None
            first_lift_e = err["strict_lift"][i] if s["strict_lift"] is not None else None
            uninterrupted = s["strict_lift"] is not None and s["net_clear_break"] is None
            clean_ever = s["strict_home"] is not None and (s["net_clear_break"] is None or
                                                           s["strict_home"] < s["net_clear_break"])
            lanes.append(dict(lane=i, q_home=q0[i], initial_cube_xyz_wxyz=cube0[i], cube_half_size_m=half[i],
                 first_tick=s, e_at_native_stable_rad=first_grasp_e, e_at_strict_lift_rad=first_lift_e,
                 e_lift_minus_grasp_rad=(first_lift_e-first_grasp_e if first_lift_e is not None else None),
                 e_at_end_rad=end_error[i], native_held_lift_end=bool(native_held[i]),
                 native_home_end=bool(native_home[i]),native_home_ever=bool(native_ever_home[i]),
                 strict_lift_end=bool(held[i]),strict_home_end=bool(strict[i]),strict_home_ever=s["strict_home"] is not None,
                 uninterrupted_clear_end=uninterrupted, uninterrupted_home_ever=clean_ever,
                 uninterrupted_home_end=bool(strict[i]) and uninterrupted))
        keys = ("native_home_end","native_home_ever","native_held_lift_end","strict_lift_end",
                "strict_home_end","strict_home_ever","uninterrupted_clear_end","uninterrupted_home_ever","uninterrupted_home_end")
        counts = {k:sum(r[k] for r in lanes) for k in keys}
        counts.update(native_stable_ever=sum(v>0 for v in steps["native_stable"]),
                      strict_lift_ever=sum(v>0 for v in steps["strict_lift"]),
                      resupported_after_lift=sum(v>0 for v in steps["resupport"]))
        return dict(schema=1, evaluation=row["evaluation"], seed=row["seed"],
                    checkpoint_iteration=row["checkpoint_iteration"], phase=row["phase"],
                    n=len(lanes), ticks=self.tick, counts=counts, lanes=lanes)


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
    carry_eval = _CarryEvalMetrics()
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
        carry_eval.reset(u)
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
        carry_eval.observe((count-1) % 320 + 1, u, info)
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
                'home_dense_raw': info['home_dense_raw'],
                'home_error_l2': info['home_error_l2'],
                'held_lift_fraction': info['home_held_lift'].float(),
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
            per_scene = dict(eval_iteration=row['checkpoint_iteration'], seed=trace.seed,
                             errors=info['home_error_l2'].detach().cpu().tolist(),
                             held=info['home_held_lift'].detach().cpu().tolist(),
                             grasp=info['grasp_ever'].detach().cpu().tolist(),
                             lifted=info['lift_ever'].detach().cpu().tolist(),
                             home=info['home_current'].detach().cpu().tolist())
            with (HERE/'HOME_EVAL_LANES.jsonl').open('a') as stream:
                stream.write(json.dumps(per_scene) + '\n')
            with (HERE/'HOME_RETURN_EVAL.jsonl').open('a') as carry_file:
                carry_file.write(json.dumps(carry_eval.summary(u, info, row), separators=(',',':'), allow_nan=False) + '\n')
            ever, metrics = {}, {}
        return out
    env.step = step
    return env


gym.make = make
if PHASE != 'heldout':
    assert PHASE == 'finetune_dense_home'
runpy.run_module('lerobot_sim2real.scripts.train_ppo_rgb', run_name='__main__')
print('FLEET_PPO_RETURNED_SUCCESSFULLY', PHASE, task.CONTROL, task.REWARD, flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
