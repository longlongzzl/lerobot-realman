"""Installed StackCube numerical reward; RM75 opening and unequal box heights adapted.
No actor inputs, physics, coefficients, empty-close bonus, recovery history or teacher.
"""
from pathlib import Path
import ast,copy,hashlib,json
import torch
ROOT=Path(__file__).parent
META=json.loads((ROOT/'reference/RUNTIME_REWARD_PROVENANCE.json').read_bytes())
REF=ROOT/'reference/runtime_compute_dense_reward.py';NORM=ROOT/'reference/runtime_compute_normalized_dense_reward.py'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(REF.read_bytes())==META['method_artifacts']['compute_dense_reward']
assert sha(NORM.read_bytes())==META['method_artifacts']['compute_normalized_dense_reward']
original=ast.parse(REF.read_text(encoding='utf-8')).body[0]
norm=ast.parse(NORM.read_text(encoding='utf-8')).body[0]
assert isinstance(norm.body[0].value,ast.BinOp)and isinstance(norm.body[0].value.op,ast.Div)and norm.body[0].value.right.value==8
height_old=ast.parse('self.cube_half_size[2] * 2',mode='eval').body
height_new=ast.parse('(self.cube_half_sizes + self.target_cuboid_half_height)',mode='eval').body
dump=lambda n:ast.dump(n,include_attributes=False)
width_index=next(i for i,n in enumerate(original.body)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='gripper_width'for t in n.targets))
width_old=copy.deepcopy(original.body[width_index])
open_old=copy.deepcopy(next(n.value for n in original.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='ungrasp_reward'for t in n.targets)))
counts=dict(cubeA_alias=0,cubeB_alias=0,height_sum=0,remove_Panda_width=0,RM75_opening=0)
class Adapt(ast.NodeTransformer):
 def visit_Attribute(self,n):
  n=self.generic_visit(n)
  if n.attr=='cubeA':n.attr='cube_a';counts['cubeA_alias']+=1
  elif n.attr=='cubeB':n.attr='cube_b';counts['cubeB_alias']+=1
  return n
 def visit_BinOp(self,n):
  if dump(n)==dump(height_old):counts['height_sum']+=1;return ast.copy_location(copy.deepcopy(height_new),n)
  return self.generic_visit(n)
 def visit_Assign(self,n):
  if any(isinstance(t,ast.Name)and t.id=='gripper_width'for t in n.targets):counts['remove_Panda_width']+=1;return None
  n=self.generic_visit(n)
  if any(isinstance(t,ast.Name)and t.id=='ungrasp_reward'for t in n.targets):n.value=ast.parse('self._compute_gripper_open_reward()',mode='eval').body;counts['RM75_opening']+=1
  return n
adapted=ast.fix_missing_locations(Adapt().visit(copy.deepcopy(original)))
assert counts==dict(cubeA_alias=4,cubeB_alias=1,height_sum=1,remove_Panda_width=1,RM75_opening=1),counts
class Restore(ast.NodeTransformer):
 def visit_Attribute(self,n):
  n=self.generic_visit(n)
  if n.attr=='cube_a':n.attr='cubeA'
  elif n.attr=='cube_b':n.attr='cubeB'
  return n
 def visit_BinOp(self,n):
  if dump(n)==dump(height_new):return ast.copy_location(copy.deepcopy(height_old),n)
  return self.generic_visit(n)
 def visit_Assign(self,n):
  n=self.generic_visit(n)
  if any(isinstance(t,ast.Name)and t.id=='ungrasp_reward'for t in n.targets):n.value=copy.deepcopy(open_old)
  return n
restored=Restore().visit(copy.deepcopy(adapted));restored.body.insert(width_index,width_old)
assert dump(restored)==dump(original),'Any undeclared change to library reward is forbidden'
tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),adapted],type_ignores=[])
ns={'torch':torch};exec(compile(ast.fix_missing_locations(tree),str(REF),'exec'),ns)
reward=ns['compute_dense_reward']

# Copy the two target-position statements from the project's two-block Stack.
# Apply them to a copy of the adapted library body, for the red-on-blue pair only.
project = ROOT / 'reference/task_source.py'
project_tree = ast.parse(project.read_text(encoding='utf-8-sig'))
project_class = next(n for n in project_tree.body if isinstance(n, ast.ClassDef)
                     and n.name == 'RM75StackCubeEnv')
project_reward = next(n for n in project_class.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'compute_dense_reward')
def assignment_name(node):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id

offset_index = next(i for i, n in enumerate(project_reward.body)
                    if assignment_name(n) == 'cubeA_to_goal_xy_dist')
offset_nodes = project_reward.body[offset_index:offset_index + 2]
assert [ast.unparse(n) for n in offset_nodes] == [
    "cubeA_to_goal_xy_dist = torch.linalg.norm(goal_xyz[:, :2] - cubeA_pos[:, :2], axis=1)",
    "goal_xyz[:, 2] = torch.where(cubeA_to_goal_xy_dist < 0.02, goal_xyz[:, 2], goal_xyz[:, 2] + 0.03)",
]
transport_body = copy.deepcopy(adapted)
place_index = next(i for i, n in enumerate(transport_body.body)
                   if assignment_name(n) == 'cubeA_to_goal_dist')
transport_body.body[place_index:place_index] = copy.deepcopy(offset_nodes)
transport_body.name = 'compute_transport_reward'
transport_tree = ast.Module(body=[ast.ImportFrom(module='__future__',
                            names=[ast.alias(name='annotations')],level=0),transport_body],type_ignores=[])
exec(compile(ast.fix_missing_locations(transport_tree),str(project),'exec'),ns)
transport_reward = ns['compute_transport_reward']

def source_proof():
 return dict(AB_transport_offset_m=.03,AB_transport_xy_threshold_m=.02,transport_from_project_Stack=True,library_full_file_sha256=META['full_file_sha256'],library_source_path=META['path'],original_method_ast_sha256=sha(dump(original).encode()),adapted_method_ast_sha256=sha(dump(adapted).encode()),declared_adaptations=counts,original_AST_recovered_exactly=True,numerical_reward_coefficients_unchanged=True,normalization_divisor=8,empty_close_reward_added=False,additional_lift_or_table_penalties_added=False,recovery_wrapper_used=False,physics_or_actor_changed=False)
