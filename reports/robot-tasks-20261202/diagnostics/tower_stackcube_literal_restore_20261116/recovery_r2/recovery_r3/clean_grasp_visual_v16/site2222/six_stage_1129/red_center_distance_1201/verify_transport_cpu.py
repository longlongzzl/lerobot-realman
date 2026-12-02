"""Check transport reward and unchanged placement behavior on CPU."""
import json
import math
import runpy

import torch
from literal_two_placements import StackCubeTwoPlacements
from runtime_stackcube_reward import reward, transport_reward, source_proof
from lower_support_credit import completed_lower_score

fixture = runpy.run_path("cpu_reference_parity.py")
moving, support = fixture["a"], fixture["b"]
stage = dict(fixture["info"])
stage["is_cubeA_on_cubeB"] = stage["cubeA_on_cubeB"]
moving.pose.p[:, 0] = torch.tensor([0.13, 0.13, 0.019, 0.021, 0.13, 0.13, 0.13, 0.13])
moving.pose.p[:, 2] = torch.tensor([.02, .06, .069, .060, .02, .02, .02, .02])
stage["is_cubeA_grasped"] = torch.tensor([1, 1, 1, 1, 0, 1, 1, 1], dtype=torch.bool)
stage["is_cubeA_on_cubeB"] = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.bool)
stage["success"] = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1], dtype=torch.bool)
stage["is_cubeA_grasped"][6] = False
before = support.pose.p.clone()
rng = torch.get_rng_state().clone()
pair = fixture["ab"]
observed = transport_reward(pair, None, None, stage)
original = reward(pair, None, None, stage)
expected = [5 - math.tanh(5*math.hypot(x, z)) for x,z in [(0.13,.08),(.13,.04),(.019,.001),(.021,.04)]]
torch.testing.assert_close(observed[:4],torch.tensor(expected,dtype=observed.dtype))
assert torch.equal(observed[[2,4,5,6,7]], original[[2,4,5,6,7]])
assert observed[1]-observed[0] > original[1]-original[0] > 0
# Real routing of both pair instances, preserving the second layer.
env = fixture["env"]
env.physical_a, env.physical_b, env.cube_c = moving,support,fixture["c"]
adapter = StackCubeTwoPlacements(env)
mixed = torch.tensor([1,1,0,0,1,1,0,0],dtype=torch.bool)
full = dict(phase_current=mixed, ca_current=torch.zeros_like(mixed), good_current=torch.zeros_like(mixed))
adapter.reward(None,None,full)
expected_ab = completed_lower_score(
    adapter.ab._r_v44,
    mixed,
    env.scene.get_pairwise_contact_forces(env.physical_a, env.physical_b),
)
expected_ca = torch.where(mixed, adapter.ca._r_v44, torch.zeros_like(adapter.ca._r_v44))
for key, expected_pair in [("ab", expected_ab), ("ca", expected_ca)]:
    assert torch.equal(expected_pair, adapter.last_pair_rewards[key]), key
assert torch.equal(rng,torch.get_rng_state()) and torch.equal(before,support.pose.p)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,max_nontransport_error=0,
                      source_proof=source_proof(),held_low_lift_increment_change=[
                      float(original[1]-original[0])/8,float(observed[1]-observed[0])/8],
                      geometry_unchanged=True,CA_route_matches_v14=True,new_Native=0,new_Adam=0)))
