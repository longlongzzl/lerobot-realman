from pathlib import Path
b=Path('/data-training/zz/claude_robot_rl');q=b/'out/dispatcher_ops16'
for base in [b/'code',b/'envs/maniskill3/lib']:
 for p in base.rglob('*.py'):
  if 'realman' not in str(p).lower() or 'class RM75Robot' not in p.read_text(errors='ignore'):continue
  ls=p.read_text().splitlines()
  for i,l in enumerate(ls):
   if any(k in l.lower() for k in ('drive','joint_names','mimic','gripper_','urdf_path')):print(l[:180])
  break
 else:continue
 break

