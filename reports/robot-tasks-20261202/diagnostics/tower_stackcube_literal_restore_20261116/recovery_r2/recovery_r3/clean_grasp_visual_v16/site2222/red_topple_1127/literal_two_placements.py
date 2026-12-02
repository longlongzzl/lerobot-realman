"""Two uses of installed library StackCube reward; robot/box adapters declared in source_proof.

Runtime activity and authorization are recorded outside this pure reward module. Caller supplies existing full-task physical
phase/CA geometry/good-current predicates; these never enter the actor.
The reported full goal remains the existing separate 20-tick contract.
"""
import torch
from green_carry_reward import GreenCarryReward
from lower_support_credit import completed_lower_score
from clean_grasp_reward import score_pair, table_cost
from literal_stackcube_pair import StackCubePair
from runtime_stackcube_reward import reward as runtime_reward, transport_reward
class StackCubeTwoPlacements:
 def __init__(self,env):
  self.env=env
  self.upper_carry=GreenCarryReward(env._elapsed_steps)
  self.ab=StackCubePair(env,env.physical_a,env.physical_b,.02,.025)
  self.ca=StackCubePair(env,env.cube_c,env.physical_a,.015,.02)
 def reset(self,ids):
  self.ab.reset(ids);self.ca.reset(ids);self.upper_carry.reset(ids)
 @staticmethod
 def _original_reward(pair,obs,action,active,geometry=None,success=None,*,transport=False,upper=None,supported=None):
  info=pair.evaluate()
  if geometry is not None:
   # Necessary top-cube goal tolerance/upright adaptation only. No formula change.
   info=dict(info);info['cubeA_on_cubeB']=geometry
   info['release_ready']=geometry & info['robot_touching_cubeA'] & ~info['goal_cube_toppled']
   info['placed_after_release']=geometry & ~info['robot_touching_cubeA'] & ~info['goal_cube_toppled']
   info['success']=info['placed_after_release'] & info['cubeA_is_stable'] & info['robot_static']
  if success is not None:info['success']=info['success'] & success
  state=pair._retry4
  previous={k:v.clone()for k,v in vars(state).items()if torch.is_tensor(v)}
  mapped=dict(info);mapped['is_cubeA_on_cubeB']=info['cubeA_on_cubeB']
  reward_fn = transport_reward if transport else runtime_reward
  result=score_pair(pair,obs,action,mapped,reward_fn,carry_contrast=transport)
  if upper is not None:
   result=upper.apply(pair,mapped,supported,result)
  pair._r_v44=result.detach().clone() # Diagnostic readback of the active dense result.
  # Inactive pair receives no hidden recovery/debit history. Formula unchanged.
  for k,v in previous.items():setattr(state,k,torch.where(active,getattr(state,k),v))
  return torch.where(active,result,torch.zeros_like(result))
 def reward(self,obs,action,info):
  active=torch.ones(self.env.num_envs,dtype=torch.bool,device=self.env.device)
  ab=self._original_reward(self.ab,obs,action,active,transport=True)
  force=self.env.scene.get_pairwise_contact_forces(self.env.physical_a,self.env.physical_b)
  ab=completed_lower_score(ab,info['phase_current'],force)
  ca=self._original_reward(self.ca,obs,action,info['phase_current'].bool(),info['ca_current'].bool(),info['good_current'].bool(),
                           upper=self.upper_carry,supported=info['phase_current'] & (force.norm(dim=-1)>.05))
  # CA's physical support is red. The recorded release survives a later loss of support.
  red_toppled = self.env._released_lower.ready & self.ca._compute_goal_cube_toppled()
  self.last_pair_rewards=dict(ab=ab.detach(),ca=ca.detach(),red_toppled=red_toppled.detach())
  touch=self.env._compute_contact_mask(self.env.gripper_links,self.env.table_scene.table)
  return ab+ca-table_cost(touch) - 2.0 * red_toppled.to(ab.dtype)
