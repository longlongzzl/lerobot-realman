"""Read one stable saved checkpoint and verify optimizer progress from CP211."""
import hashlib
import io
import json
from pathlib import Path
import os
import subprocess
import time

work = Path('/data-training/zz/claude_robot_rl/out/stack_pick_grasp95_cp211_resume_zz_20261201_r1')
queue = work.parent/'dispatcher_ops16'
job = work.name
row = next(r for l in (queue/'queue.jsonl').read_text().splitlines() if l.strip()
           for r in [json.loads(l)] if r['id']==job)
if row['status']!='running':
    raise SystemExit(json.dumps({'status':row['status']}))
program = """
from pathlib import Path
from resume_state import PARENT_UPDATES, read_parent
import hashlib, io, json, torch
from time import sleep
art=Path('artifacts')
parent=read_parent('inputs/resume_parent.pt')
for attempt in range(4):
    first=json.loads((art/'resume.pt.json').read_text())
    raw=(art/'resume.pt').read_bytes()
    second=json.loads((art/'resume.pt.json').read_text())
    if first==second and hashlib.sha256(raw).hexdigest()==first['sha256']:
        break
    sleep(.3)
else:
    raise SystemExit('checkpoint was being updated')
current=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
published_budget=json.loads((art/'BUDGET.json').read_text())
budget=current['budget']
assert (current['step'],current['iteration'])==(first['step'],first['iteration'])
assert published_budget['completed_model_steps']>=current['step'] and current['iteration']>=212
assert current['step']==current['iteration']*40960
assert budget['charged_model_steps']==current['step']+40960
assert budget['authorized_model_step_cap']==23106432
changed_tensors=sum(not torch.equal(w,parent['agent'][k]) for k,w in current['agent'].items())
assert changed_tensors>0 and all(v.isfinite().all() for v in current['agent'].values())
adam=current['optimizer']['state']
assert len(adam)==len(parent['optimizer']['state'])==59
committed=budget['actual_optimizer_updates']
counts=[int(s['step']) for s in adam.values()]
assert min(counts)==max(counts)==committed>PARENT_UPDATES
assert all(g['lr']==1e-4 for g in current['optimizer']['param_groups'])
records={int(r['iteration']):r for line in (Path('health.jsonl')).read_text().splitlines()
         if line and line.endswith('}') for r in [json.loads(line)]}
applied=records[212]['actual']
assert applied>0 and records[212]['step']==8683520
assert committed-PARENT_UPDATES==sum(records[i]['actual'] for i in range(212,current['iteration']+1))
print(json.dumps(dict(passed=True,checkpoint=first,model_tensors_changed=changed_tensors,adam_states=len(adam),
                      charged_model_steps=budget['charged_model_steps'],optimizer_updates=committed,
                      added_updates=committed-PARENT_UPDATES,round_212=records[212])))
"""
env = {**os.environ, **row['env'], 'CUDA_VISIBLE_DEVICES': ''}
res = subprocess.run([row['command'][0],'-B','-c',program],cwd=work,env=env,capture_output=True,text=True,timeout=50)
if res.returncode != 0:
    raise SystemExit(res.stderr[-5000:])
print(res.stdout.strip())

