from pathlib import Path
import runpy,io,contextlib,json,torch
assert not torch.cuda.is_initialized();torch.set_num_threads(2)
with contextlib.redirect_stdout(io.StringIO()):
 d=runpy.run_path('cpu_reference_parity.py')
 runpy.run_path('cpu_two_placements.py')
from runtime_stackcube_reward import reward,source_proof
pair=d['ab'];info=dict(d['info']);info['is_cubeA_on_cubeB']=info['cubeA_on_cubeB']
qpos=d['qpos'].clone();rng=torch.get_rng_state().clone();poses=[a.pose.raw_pose.clone()for a in[d['a'],d['b'],d['c']]]
r=reward(pair,None,None,info);expected=torch.tensor([5.,7.,7.,8.,7.,5.,2.,2.]);assert torch.allclose(r,expected,atol=1e-6),(r,expected)
ordinary=dict(info,is_cubeA_grasped=torch.zeros(8,dtype=torch.bool),is_cubeA_on_cubeB=torch.zeros(8,dtype=torch.bool),success=torch.zeros(8,dtype=torch.bool))
neutral=reward(pair,None,None,ordinary);assert torch.allclose(neutral,torch.full((8,),2.),atol=1e-6),neutral
on_b=dict(info,is_cubeA_grasped=torch.ones(8,dtype=torch.bool),is_cubeA_on_cubeB=torch.ones(8,dtype=torch.bool),success=torch.zeros(8,dtype=torch.bool))
held_ready=reward(pair,None,None,on_b);opening=pair._compute_gripper_open_reward();assert torch.allclose(held_ready,6+(opening+1)/2,atol=1e-6)
ca=d['ca'];r_ca=reward(ca,None,None,info);expected_ca=expected.clone();expected_ca[-2:]=2*(1-torch.tanh(torch.tensor(5*.035)));assert torch.allclose(r_ca,expected_ca,atol=1e-6),(r_ca,expected_ca)
assert torch.equal(qpos,d['qpos'])and torch.equal(rng,torch.get_rng_state())and all(torch.equal(a.pose.raw_pose,p)for a,p in zip([d['a'],d['b'],d['c']],poses))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,source_proof=source_proof(),adapted_library_eight_branches=r.tolist(),expected=expected.tolist(),CA_actual=r_ca.tolist(),CA_expected=expected_ca.tolist(),unequal_height_TCP_distance_accounted_for=True,
 ordinary_reward_independent_of_empty_closure=True,held_on_support_opening_reward_matches_library=True,mixed_active_inactive_phase_fixture_passed=True,
 original_library_coefficients_unchanged=True,normalization_divisor=8,physical_state_and_rng_unchanged=True,training_selected=False,Native_performance_proven=False,new_Native=0,new_controls=0,new_Scene=0,new_Adam=0,actor_forwards=0,task_complete=False)))
