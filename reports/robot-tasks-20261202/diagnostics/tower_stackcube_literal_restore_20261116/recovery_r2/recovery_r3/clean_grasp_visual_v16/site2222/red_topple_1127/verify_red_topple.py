"""Exercise the deployed reward on tilted, upright and unreleased supports."""
import importlib.util
import json
import math
from pathlib import Path
import runpy

import torch

from literal_two_placements import StackCubeTwoPlacements
from release_history import ReleaseHistory


def verify():
    parent = Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
    spec = importlib.util.spec_from_file_location('baseline_stack_pairs', parent / 'literal_two_placements.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    fixture = runpy.run_path(str(parent / 'cpu_reference_parity.py'))
    env = fixture['env']
    red, blue, green = [fixture[key] for key in 'abc']
    env.physical_a, env.physical_b, env.cube_c = red, blue, green
    env._elapsed_steps = torch.zeros(8, dtype=torch.long)
    env._released_lower = ReleaseHistory(env._elapsed_steps)
    old = baseline.StackCubeTwoPlacements(env)
    new = StackCubeTwoPlacements(env)
    assert new.ca.cube_b is red
    released = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
    for tick in range(1, 11):
        env._elapsed_steps[:] = tick
        env._released_lower.observe(env._elapsed_steps, released)
        assert torch.equal(env._released_lower.ready, released if tick == 10 else torch.zeros_like(released))
    rng = torch.get_rng_state().clone()

    def tilt(body, angles, axis):
        half_angle = torch.tensor(angles) * (math.pi / 360)
        quat = torch.zeros(8, 4)
        quat[:, 0] = half_angle.cos()
        quat[:, axis] = half_angle.sin()
        body.pose.q.copy_(quat)
        body.pose.raw_pose[:, 3:7].copy_(quat)

    tilt(red, [0, 29.99, 30.01, 90, 119, -35, 80, 100], 1)
    tilt(blue, [90, 60, 0, 0, 0, 0, 0, 0], 2)
    tilt(green, [45, 70, 0, 0, 0, 0, 0, 0], 1)
    info = dict(phase_current=torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool),
                ca_current=torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool),
                good_current=torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool))
    expected = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0], dtype=torch.bool)

    def check(mask):
        reference = old.reward(None, None, info)
        actual = new.reward(None, None, info)
        assert torch.equal(new.last_pair_rewards['red_toppled'], mask)
        for role in ('ab', 'ca'):
            assert torch.equal(new.last_pair_rewards[role], old.last_pair_rewards[role])
        torch.testing.assert_close(actual / 8, reference / 8 - mask.float() * .25, rtol=0, atol=2e-7)

    check(expected)
    check(expected)
    ids = torch.tensor([3, 4])
    env._released_lower.reset(ids)
    old.reset(ids)
    new.reset(ids)
    expected[ids] = False
    check(expected)
    tilt(red, [0] * 8, 1)
    check(torch.zeros_like(expected))
    assert torch.equal(rng, torch.get_rng_state()) and not torch.cuda.is_initialized()
    return dict(passed=True, CPU_only=True, comparisons=32, raw_penalty=2, normalized_penalty=.25,
                original_threshold_degrees=30, gate_steps=10, preserved_pair_rewards=True,
                partial_reset=True, correct_actor=True, still_penalized_when_lower_support_lost=True)


if __name__ == '__main__':
    print(json.dumps(verify()))
