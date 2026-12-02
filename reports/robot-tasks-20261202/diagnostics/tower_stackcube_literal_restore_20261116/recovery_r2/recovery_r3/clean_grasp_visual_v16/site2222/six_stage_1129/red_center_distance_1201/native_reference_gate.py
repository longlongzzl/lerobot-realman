"""Zero-control binding check on the real initial three-block Native state."""
import copy,hashlib,pathlib
import torch
from literal_two_placements import StackCubeTwoPlacements
from runtime_stackcube_reward import source_proof
from literal_stackcube_pair import source_proof as project_geometry_source_proof
VERSION='tower_six_stage_red_center_distance_v5'
def validate(u):
 gripper=u.agent.controller.controllers['gripper'].config
 arm=u.agent.controller.controllers['arm'].config
 if gripper.use_delta or not gripper.normalize_action or abs(float(gripper.lower))>1e-7 or abs(float(gripper.upper)-.91)>1e-7:raise ValueError('user absolute gripper config changed')
 if not arm.use_delta or not arm.use_target or not torch.allclose(torch.as_tensor(arm.lower),torch.full_like(torch.as_tensor(arm.lower),-.05))or not torch.allclose(torch.as_tensor(arm.upper),torch.full_like(torch.as_tensor(arm.upper),.05)):raise ValueError('original Stack arm config changed')
 rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
 counters={k:getattr(u,k).clone()for k in ['_full_count','_full_last']if hasattr(u,k)}
 had=hasattr(u,'_stack_pairs');previous=getattr(u,'_stack_pairs',None)
 def clone(d):return{k:v.clone()if torch.is_tensor(v)else v for k,v in d.items()}
 old=clone(vars(previous))if had else None
 released_snapshot=clone(vars(u._released_lower))
 payments=dict(previous.last_pair_rewards) if had else {}
 pair_state=[(p,clone(vars(p)),clone(vars(p._retry4)))for p in [previous.ab,previous.ca]]if had else []
 try:
  info=u.evaluate()
  if bool(info['phase_current'].any())or bool(info['good_current'].any()):raise ValueError('not a separated natural table start')
  action=torch.zeros(u.num_envs,8,device=u.device)
  actual=u.compute_dense_reward(None,action,info)
  repeated=u.compute_dense_reward(None,action,info)
  expected=StackCubeTwoPlacements(u).reward(None,action,{k:v for k,v in info.items() if k!='_six_stage_reward'})
  if not isinstance(u._stack_pairs,StackCubeTwoPlacements):raise ValueError('literal pair adapter not actually active')
  if not torch.isfinite(actual).all()or not torch.allclose(actual,expected,atol=1e-6,rtol=0)or not torch.equal(actual,repeated):raise ValueError(('initial six-stage readback mismatch', actual.tolist(), expected.tolist(),u._elapsed_steps.tolist(),u._stack_pairs.last_pair_rewards['collision'].tolist()))
  normalized=u.compute_normalized_dense_reward(None,action,info)
  if not torch.allclose(normalized,actual/8,atol=1e-7,rtol=0):raise ValueError('library normalization must remain /8')
  error=float((actual-expected).abs().max());first=actual[:4].cpu().tolist()
 finally:
  vars(u._released_lower).update(released_snapshot)
  if had:
   vars(previous).clear();vars(previous).update(old)
   for p,d,s in pair_state:
    vars(p).clear();vars(p).update(d);vars(p._retry4).clear();vars(p._retry4).update(s)
   previous.last_pair_rewards=payments
   u._stack_pairs=previous
  elif hasattr(u,'_stack_pairs'):del u._stack_pairs
  for k,v in counters.items():getattr(u,k).copy_(v)
 if not torch.equal(torch.get_rng_state(),rng)or any(not torch.equal(a,b)for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all())):raise ValueError('reward readback consumed policy RNG')
 from visual_binding import inspect
 visual=inspect(u)
 return dict(passed=True,visual=visual,clean_grasp_requires_no_table=True,reward_version=VERSION,actual_current_initial_reward_verified=True,reward_max_abs_error=error,first_four_raw_rewards=first,same_tick_repeatable=True,original_source_proof=source_proof(),project_geometry_helper_provenance=project_geometry_source_proof(),normalization_divisor=8,six_stage_reward_active=True,library_reward_active=False,absolute_gripper_configuration_verified=True,absolute_execution_target_mapping_not_yet_measured=True,original_arm_delta_target_configuration_verified=True,policy_actions=0,optimizer_updates=0,new_scene_steps=0,new_controls=0,all_reward_history_and_goal_counters_restored=True,scope='Actual initial-state source/reward/config binding only. CPU branch fixtures are separate; learned lift/release/full task not implied.')
