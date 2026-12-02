"""Literal frozen StackCube pair. No new reward formula, NN, actor or sim step.

This is a reusable CPU-checkable pair module, not a new training recipe.
Pair sizes select A/B or C/A. Source methods and deployed v4c wrapper are
compiled unchanged. The full three-block stage adapter remains to be reviewed.
"""
from pathlib import Path
import ast,hashlib,types
import numpy as np
import torch
ROOT=Path(__file__).parent
TASK=ROOT/'reference/task_source.py'
RETRY=ROOT/'reference/stack_reward_v4c.py'
NAMES={'evaluate','compute_dense_reward','_compute_stack_target_pos','_compute_goal_cube_toppled','_compute_gripper_open_reward'}
def _compile(nodes,ns,filename):
 tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+nodes,type_ignores=[])
 exec(compile(ast.fix_missing_locations(tree),str(filename),'exec'),ns)
 return ns
assert hashlib.sha256(TASK.read_bytes()).hexdigest()=='7303c897eec9de8639cd6dce43559f978f4e9099b6c118667cd617815e2ff5a1'
tree=ast.parse(TASK.read_text(encoding='utf-8-sig'))
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='RM75StackCubeEnv')
methods=[n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name in NAMES]
constant=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='TARGET_CUBOID_UPRIGHT_Z_THRESHOLD'for t in n.targets))
ns=_compile([constant]+methods,{'torch':torch,'np':np},TASK)
rt=ast.parse(RETRY.read_text(encoding='utf-8-sig'))
failure=next(n for n in rt.body if isinstance(n,ast.ClassDef)and n.name=='FailureState')
install=next(n for n in rt.body if isinstance(n,ast.FunctionDef)and n.name=='install')
wrapper=next(n for n in install.body if isinstance(n,ast.FunctionDef)and n.name=='reward')
import os
rns=_compile([failure,wrapper],{'torch':torch,'os':os,'original':ns['compute_dense_reward']},RETRY)
class StackCubePair:
 def __init__(self,env,moving,support,moving_half,support_half):
  self.env=env;self.cube_a=moving;self.cube_b=support
  self.cube_half_sizes=torch.full((env.num_envs,),float(moving_half),device=env.device)
  self.target_cuboid_half_sizes=torch.full((env.num_envs,3),float(support_half),device=env.device)
  self.target_cuboid_half_height=self.target_cuboid_half_sizes[:,2]
  self._retry4=rns['FailureState'](env.num_envs,env.device)
 def __getattr__(self,name):return getattr(self.env,name)
 def reset(self,ids):self._retry4.reset(ids)
 def reward(self,obs,action,*,deployed_v4c=True):
  info=self.evaluate()
  return rns['reward'](self,obs,action,info)if deployed_v4c else self.compute_dense_reward(obs,action,info)
for name in NAMES:setattr(StackCubePair,name,ns[name])
def source_proof():
 return dict(task_sha256=hashlib.sha256(TASK.read_bytes()).hexdigest(),v4c_sha256=hashlib.sha256(RETRY.read_bytes()).hexdigest(),unmodified_methods=sorted(NAMES),methods_ast_sha256={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()for n in methods},failure_state_ast_sha256=hashlib.sha256(ast.dump(failure,include_attributes=False).encode()).hexdigest(),deployed_wrapper_ast_sha256=hashlib.sha256(ast.dump(wrapper,include_attributes=False).encode()).hexdigest(),physics_steps=0,optimizer_updates=0)
