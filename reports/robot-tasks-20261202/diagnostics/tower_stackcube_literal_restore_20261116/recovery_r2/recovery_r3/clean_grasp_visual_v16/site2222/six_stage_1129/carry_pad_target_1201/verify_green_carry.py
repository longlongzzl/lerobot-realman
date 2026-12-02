"""Match both real pair branches, then exercise repeated reads and partial resets."""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys

import torch

from green_carry_reward import GreenCarryReward
from literal_two_placements import StackCubeTwoPlacements
from release_history import ReleaseHistory
from runtime_stackcube_reward import transport_reward
from lift_geometry import bottom_clearance


def verify(parent):
    spec = importlib.util.spec_from_file_location('parent_pairs', parent/'literal_two_placements.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    fixture = runpy.run_path(str(parent/'cpu_reference_parity.py'))
    env = fixture['env']
    env._elapsed_steps = torch.zeros(8, dtype=torch.long)
    env._released_lower = ReleaseHistory(env._elapsed_steps)
    env._released_lower.ready[:] = True
    env.physical_a, env.physical_b, env.cube_c = (fixture[k] for k in 'abc')
    red, green = env.physical_a, env.cube_c
    force = torch.zeros(8, 3)
    force[:, 2] = .9
    env.scene.get_pairwise_contact_forces = lambda a, b: force
    phase = torch.ones(8, dtype=torch.bool)
    goal_pose = torch.zeros_like(phase)
    success = torch.zeros_like(phase)
    info = dict(phase_current=phase, ca_current=goal_pose, good_current=success)
    grip = fixture['grips'][id(green)]
    grip[:] = True
    fixture['table_touch'][:] = False
    green.pose.p[:, 0] = torch.tensor([.1, .0199, .02, .090, .08, .09, .11, .07])
    green.pose.p[:, 2] = .10
    rng = torch.get_rng_state().clone()
    base = original.StackCubeTwoPlacements(env)
    cand = StackCubeTwoPlacements(env)
    probes = 0
    def check(expected):
        nonlocal probes
        ref = base.reward(None, None, info)
        val = cand.reward(None, None, info)
        pair = cand.ca
        params = pair.evaluate()
        clean = params['is_cubeA_grasped'] & ~params['touching_table']
        routed = dict(params, is_cubeA_grasped=clean, is_cubeA_on_cubeB=goal_pose, success=success)
        # Invoke the actual reference project's transport code independently.
        raw = transport_reward(pair, None, None, routed)
        transfer = 3 + 2 * (raw - 4) - (bottom_clearance(green.pose, pair.cube_half_sizes) <= .04).float()
        mask = torch.tensor(expected, dtype=torch.bool)
        upper = torch.where(mask, transfer, base.last_pair_rewards['ca'])
        torch.testing.assert_close(cand.last_pair_rewards['ca'], upper, atol=2e-6, rtol=0)
        assert torch.equal(cand.last_pair_rewards['ab'], base.last_pair_rewards['ab'])
        assert torch.equal(val[~mask], ref[~mask])
        torch.testing.assert_close(val, ref + (upper-base.last_pair_rewards['ca']), atol=2e-6, rtol=0)
        probes += 8
    never = [False]*8
    for tick in range(11):
        env._elapsed_steps[:] = tick
        env._released_lower.ready[3] = tick >= 4
        force[4, 2] = .05 if tick == 7 else .9
        grip[5] = tick != 8
        fixture['table_touch'][6] = tick == 9
        green.pose.p[7, 2] = .045 if tick == 10 else .10
        check(never)
        check(never)
    for tick in range(11, 23):
        env._elapsed_steps[:] = tick
        green.pose.p[7, 2] = .10
        check([True, True, True, tick>=14, tick>=18, tick>=19, tick>=20, tick>=21])
    env._elapsed_steps += 1
    fixture['table_touch'][0] = True
    goal_pose[1] = True
    grip[2] = False
    phase[3] = False
    force[4, 2] = .049
    green.pose.p[5, 2] = .045
    goal_pose[6] = success[6] = True
    check([False,False,False,False,False,True,False,True])
    subset = torch.tensor([5,7])
    cand.reset(subset)
    base.reset(subset)
    env._elapsed_steps[subset] = 0
    check(never)
    assert cand.upper_carry.qualified_at[0] == 10
    env._elapsed_steps[0] = 0
    check(never)
    assert cand.upper_carry.qualified_at[0] == -1
    history = GreenCarryReward(torch.zeros(1,dtype=torch.long))
    for tick in (1,2,3,9,10,11,12,13,14,15,16,17,18,18):
        assert not history.after_lift(torch.tensor([tick]),torch.tensor([True])).item()
    assert history.after_lift(torch.tensor([19]),torch.tensor([True])).item()
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()
    return dict(passed=True, CPU_only=True, comparisons=probes, parent_sha256=hashlib.sha256((parent/'literal_two_placements.py').read_bytes()).hexdigest(), before_lift_unchanged=True, lower_and_release_unchanged=True, source_transport_matches=True, partial_reset=True, repeated_ticks=True, rollback=True, gap=True)


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1] if len(sys.argv)>1 else '/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1'))))
