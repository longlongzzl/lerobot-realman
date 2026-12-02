"""Periodic evaluation of a side grip and lift, separate from the original stage counters."""
import torch


def update(env, step, status):
    if getattr(env, '_side_eval_step', None) == step:
        return
    valid = status['side_grip']
    if step == 0 or not hasattr(env, '_side_hold_steps'):
        env._side_hold_steps = torch.zeros_like(valid, dtype=torch.long)
        env._side_seen = torch.zeros_like(valid)
        env._side_lift_seen = torch.zeros_like(valid)
    env._side_hold_steps = torch.where(valid, env._side_hold_steps + 1, 0)
    env._side_seen |= env._side_hold_steps >= 3
    env._side_lift_seen |= env._side_seen & status['side_lift']
    env._side_eval_step = step
