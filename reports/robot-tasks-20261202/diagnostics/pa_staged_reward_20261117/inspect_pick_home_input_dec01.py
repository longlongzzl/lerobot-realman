import json,ast
from pathlib import Path
w=Path('/myhome/lpy/claude_exp_queue_20261027/pick_liftshare_physical_home_scratch_7009_20261201_r1')
out={}
for name in ['task.py','grasp_only.py','parent_v35.py']:
 s=(w/name).read_text();ls=s.splitlines()
 for node in ast.walk(ast.parse(s)):
  if isinstance(node,ast.FunctionDef) and node.name in ('_get_obs_extra','_get_obs_agent'):
   out[name+':'+node.name]='\n'.join(ls[node.lineno-1:node.lineno+17])
out['noise_lines']=[l.strip() for l in (w/'parent_v35.py').read_text().splitlines() if ('qpos' in l and 'noise' in l)][:14]
print(json.dumps(out))

