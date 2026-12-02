"""Candidate cost from BOTH actual driven gripper roots, without q7 assumptions."""
import torch
from grip_hold_credit import policy_advantage,minibatch_weights,clipped_losses,validate_surrogate

def opening_target_cost(preheld,measured_root_q,actual_root_targets):
 assert measured_root_q.ndim==2 and measured_root_q.shape==actual_root_targets.shape and measured_root_q.shape[1]==2 and preheld.shape==measured_root_q.shape[:1]
 assert bool(torch.isfinite(measured_root_q).all()) and bool(torch.isfinite(actual_root_targets).all())
 return -4.*preheld.to(measured_root_q.dtype)*(measured_root_q-actual_root_targets).clamp_min(0).mean(-1)
