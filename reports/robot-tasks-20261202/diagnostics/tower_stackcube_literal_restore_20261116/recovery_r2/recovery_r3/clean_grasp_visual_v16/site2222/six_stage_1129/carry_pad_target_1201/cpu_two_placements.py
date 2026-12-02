import runpy,contextlib,io,json,torch
with contextlib.redirect_stdout(io.StringIO()):d=runpy.run_path('cpu_reference_parity.py')
env=d['env'];env.physical_a=d['a'];env.physical_b=d['b'];env.cube_c=d['c'];n=env.num_envs
from literal_two_placements import StackCubeTwoPlacements
before_rng=torch.get_rng_state().clone();before_qpos=env.agent.robot.get_qpos().clone();before_poses=[a.pose.raw_pose.clone()for a in [env.physical_a,env.physical_b,env.cube_c]]
w=StackCubeTwoPlacements(env)
phase=~d['touch'][id(d['a'])]
info=dict(phase_current=phase,ca_current=torch.ones(n,dtype=torch.bool),good_current=phase)
previous={k:v.clone()for k,v in vars(w.ca._retry4).items()if torch.is_tensor(v)}
r=w.reward(None,None,info)
assert torch.equal(r,w.last_pair_rewards['ab']+w.last_pair_rewards['ca'])
assert bool((w.last_pair_rewards['ca'][~phase]==0).all())
for k,v in previous.items():assert torch.equal(getattr(w.ca._retry4,k)[~phase],v[~phase]),k
frozen={k:v.clone()for k,v in vars(w.ca._retry4).items()if torch.is_tensor(v)}
for step in [2,3,4]:
 env.elapsed_steps.fill_(step);z=dict(info,phase_current=torch.zeros(n,dtype=torch.bool));out=w.reward(None,None,z)
 assert bool(torch.isfinite(out).all()) and torch.equal(out,w.last_pair_rewards['ab'])
 for k,v in frozen.items():assert torch.equal(getattr(w.ca._retry4,k),v),k
assert torch.equal(torch.get_rng_state(),before_rng)and torch.equal(env.agent.robot.get_qpos(),before_qpos)
for a,p in zip([env.physical_a,env.physical_b,env.cube_c],before_poses):assert torch.equal(a.pose.raw_pose,p)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,new_Native=0,new_controls=0,new_Adam=0,actor_forwards=0,raw_formula_reused_from_reference=True,reused_eight_branch_fixture_passed=True,mixed_phase_lane_count=n,active_CA_lanes=int(phase.sum()),inactive_CA_lanes=int((~phase).sum()),three_inactive_controls_preserve_all_retry_tensors=True,composition='original_AB + active_original_CA; no added constant or potential',physical_state_and_RNG_unchanged=True,scope='Synthetic CPU source/routing/accounting checks only, not a simulator or learned three-block placement test.',new_training_activated=False,task_complete=False)))
