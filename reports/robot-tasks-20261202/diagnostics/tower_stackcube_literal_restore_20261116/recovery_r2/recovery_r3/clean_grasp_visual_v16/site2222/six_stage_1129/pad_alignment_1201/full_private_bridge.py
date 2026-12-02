"""Info-only full critic bridge. Actor observations are returned unchanged.
Clone the actual pinned vector.step globals to change ONLY get_infos dispatch;
its before-autoreset final_private_state placement remains bytecode-identical.
"""
import types,hashlib,inspect
from full_task_contract import ENV_ID
VECTOR_SHA='bc609ec50868eea137f2518ce6cdf865531397e7765d770510e0d5cd451d66ce'

def full_get_infos(original,env_id,infos):
 if env_id!=ENV_ID:return original(env_id,infos)
 value=infos['full_private_state']
 import torch
 if value.ndim!=2 or value.shape[-1]!=30 or not torch.isfinite(value).all():raise ValueError('full critic info must be finite Nx30')
 return value

def annotate(unwrapped,info):
 import torch
 value=unwrapped.full_critic_observation().detach().clone()
 if value.shape!=(unwrapped.num_envs,30) or not torch.isfinite(value).all():raise ValueError('pre-autoreset full private shape/finite')
 result=dict(info);result['full_private_state']=value
 return result

def wrap_info(env,phase,context,gym):
 class FullPrivateInfo(gym.Wrapper):
  def __init__(self,wrapped):super().__init__(wrapped);self._tower_closed=False
  def reset(self,*a,**kw):
   with context.phase(phase):
    obs,info=self.env.reset(*a,**kw);info=annotate(self.unwrapped,info)
   return obs,info
  def step(self,action):
   with context.phase(phase):
    context.before_control(self.unwrapped.num_envs)
    obs,reward,terminated,truncated,info=self.env.step(action)
    context.returned_control(self.unwrapped.num_envs)
    import torch
    if not torch.isfinite(reward).all():raise FloatingPointError('nonfinite reward')
    info=annotate(self.unwrapped,info)
    context.observe(phase,self.unwrapped,action,info)
   return obs,reward,terminated,truncated,info
  def close(self):
   if self._tower_closed:return
   self._tower_closed=True
   return self.env.close()
 return FullPrivateInfo(env)

def private_vector_class(original,source_path,*,verify=True,context=None):
 if verify:
  from pathlib import Path
  if hashlib.sha256(Path(source_path).read_bytes()).hexdigest()!=VECTOR_SHA:raise ValueError('actual vector wrapper source pin changed')
 namespace=dict(original.step.__globals__);old=namespace['get_infos']
 namespace['get_infos']=lambda env_id,infos:full_get_infos(old,env_id,infos)
 step=types.FunctionType(original.step.__code__,namespace,original.step.__name__,original.step.__defaults__,original.step.__closure__)
 step.__kwdefaults__=original.step.__kwdefaults__
 class FullPrivateVector(original):
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw)
   if context is not None:context.register_vector(self)
 FullPrivateVector.step=step
 if FullPrivateVector.step.__code__ is not original.step.__code__:raise AssertionError('vector step code changed')
 return FullPrivateVector