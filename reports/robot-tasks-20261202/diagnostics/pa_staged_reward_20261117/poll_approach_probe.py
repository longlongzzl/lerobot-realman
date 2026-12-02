from pathlib import Path
import json
P=Path('/home/lpy/claude_exp/pa_cp3062_approach_probe_22_20261126_r1')
Q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue/queue.jsonl')
job=next(x for x in map(json.loads,Q.read_bytes().splitlines()) if x['id']==P.name)
load=lambda p:json.loads(p.read_text())
v=dict(status=job['status'],exit=job.get('exit_code'),ledger=load(P/'BUDGET.json'),log=(P/'run.log').read_bytes()[-1300:].decode(errors='replace') if (P/'run.log').exists() else '')
for n in ['FAILURE','APPROACH_RESULT']:
 p=P/'artifacts'/(n+'.json')
 if p.is_file():v[n]=load(p)
if job['status']=='completed':assert job['exit_code']==0 and v['APPROACH_RESULT']['budget']['evaluation_completed']==5120
print(json.dumps(v))
