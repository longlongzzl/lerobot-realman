from pathlib import Path
import json,time
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16'); W=Q.parent/'pa_grasp_fresh50m_zz_20261126_r1'; A=W/'artifacts'
read=lambda f:json.loads(f.read_bytes())
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));b=read(W/'BUDGET.json')
j=next(j for j in rows if j['id']==W.name);print('main',j['status'],j.get('gpu'),b['training_completed'],round(time.time()-b['updated']),j.get('reason'))
for f in sorted(A.glob('eval_*.json'))[-6:]:
 e=read(f);x=[l for l in e['lanes'] if l['attempts'] and l['attempts'][0]['failure']=='empty_close'];print(e['training_completed'],{k:e['stats'][k] for k in ('episodes','ever_grasp','ever_lift','stable_lift_after_retry')},'empty/reopen',len(x),sum(i['reopened_after_failure'] for i in x))
for name in ['serial_start.json','NEEDS_MAIN.json']:
 if (Q/name).exists():print(name,read(Q/name))
p=A/'FAILURE.json'
if p.exists():print(read(p))

