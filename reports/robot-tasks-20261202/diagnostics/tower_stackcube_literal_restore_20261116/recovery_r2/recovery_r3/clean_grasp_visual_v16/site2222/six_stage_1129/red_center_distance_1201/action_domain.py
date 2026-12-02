"""Normal parameters in the normalized action domain; sampled actions unchanged."""
import math,weakref
import torch
from torch import nn
from torch.nn.utils import parametrize
MEAN_PROTOCOL='all8_Gaussian_means_tanh_v12'
STD_PROTOCOL='gripper_Normal_std_floor0p4_v12'
GRIPPER_STD_FLOOR=.4
class GripperLogStdFloor(nn.Module):
 def forward(self,value):
  return torch.cat((value[...,:-1],value[...,-1:].clamp_min(math.log(GRIPPER_STD_FLOOR))),dim=-1)
def stable_agent_class(original):
 if getattr(original,'_action_domain_class',False):return original
 class StableAgent(original):
  _action_domain_class=True
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw)
   parametrize.register_parametrization(self,'actor_logstd',GripperLogStdFloor())
   self.action_mean_protocol=MEAN_PROTOCOL;self.action_std_protocol=STD_PROTOCOL
   ref=weakref.ref(self)
   def mean_hook(module,inputs,value):
    result=torch.tanh(value);owner=ref()
    if owner is not None:owner._action_domain_last_mean=result.detach()
    return result
   self.actor_mean.register_forward_hook(mean_hook)
 return StableAgent
