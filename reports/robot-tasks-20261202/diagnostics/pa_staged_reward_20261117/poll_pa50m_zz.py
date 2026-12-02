import json
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl/out')
Q=B/'dispatcher_ops16';W=B/'pa_grasp_fresh50m_zz_20261126_r1';A=W/'artifacts'
row=next(j for j in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if j['id']==W.name)
d={k:row.get(k) for k in ['id','status','gpu','worker_pid','reason','exit_code','hold_reason']}
for n in ['BUDGET.json','artifacts/HEALTH.json','artifacts/INITIALIZATION.json','artifacts/FAILURE.json']:
 if (W/n).is_file():d[n]=json.loads((W/n).read_text())
for n in ['train.log','guard.log']:
 if (W/n).is_file():d[n]=(W/n).read_bytes()[-1900:].decode(errors='replace')
if (Q/'serial_start.json').exists():d['serial']=json.loads((Q/'serial_start.json').read_text()).get('id')
print(json.dumps(d))
