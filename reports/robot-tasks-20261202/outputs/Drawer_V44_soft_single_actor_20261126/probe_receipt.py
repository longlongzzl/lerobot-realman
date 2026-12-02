"""Translate three completed probe blocks into the scheduler's ordinary startup health format."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run_python
s="""from pathlib import Path
import json,math,hashlib,time,os
w=Path('/data-training/zz/claude_robot_rl/out/drawer_v44_soft_probe_20261126_r3')
records=[]
for p in sorted(w.glob('free_before_*.json')):
 for row in json.loads(p.read_text()):
  trace=w/(p.stem+'_'+str(row['seed'])+'.npz')
  if trace.is_file() and trace.stat().st_size and row['n']==32 and not row['physical_root_fixed'] and row['policy_steps']==240 and row['live_grip_target_max_error_rad']<2e-5 and all(math.isfinite(v) for a in row['peak_after_release'].values() if a is not None for v in a):
   records.append(dict(healthy=True,meaning='native simulator finished evaluation block',seed=row['seed'],method=p.stem,scene_transitions=row['n']*row['policy_steps'],final_returned=row['final'],source=trace.name,source_hash=hashlib.sha256(trace.read_bytes()).hexdigest(),at=trace.stat().st_mtime))
if len(records)>=3 and not (w/'health.jsonl').exists():
 with (w/'health.jsonl').open('x') as f:
  for row in records:f.write(json.dumps(row)+'\\n')
print('finished evaluation blocks',len(records),'receipt',(w/'health.jsonl').exists())
"""
result=run_python('zz-drawer',s.encode());print(result.stdout.decode(),result.stderr.decode());result.check_returncode()

