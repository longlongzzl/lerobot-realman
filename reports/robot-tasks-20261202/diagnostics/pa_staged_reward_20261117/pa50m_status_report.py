import json,time,os
from pathlib import Path
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
W=Q.parent/'pa_grasp_fresh50m_zz_20261126_r1';A=W/'artifacts'
read=lambda f:json.loads(f.read_bytes())
job=next(j for j in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if j['id']==W.name)
b=read(W/'BUDGET.json')
hs=list(map(json.loads,(A/'health.jsonl').read_bytes().splitlines())) if (A/'health.jsonl').exists() else []
ev=[read(f) for f in sorted(A.glob('eval_*.json'))]
keys=('episodes','ever_lift','ever_grasp','first_attempt_lift','stable_lift_after_retry','verified_first_failure','no_monitored_attempt','hold_end')
out=dict(status=job['status'],gpu=job.get('gpu'),exit=job.get('exit_code'),reason=job.get('reason'),budget=b,age_seconds=time.time()-b.get('updated',time.time()),health_count=len(hs),recent=[{k:v for k,v in x.items() if k in ['iteration','training_completed','actor_updates','roi_updates','critic_updates','seconds','training_metrics','post_KL']} for x in hs[-5:]],evaluations=[dict(steps=e['training_completed'],stats={k:e['stats'][k] for k in keys}) for e in ev],next_eval=next((i*5120 for i in read(W/'CONTRACT.json')['eval_rounds'] if i>(ev[-1]['iteration'] if ev else 0)),None),failure=read(A/'FAILURE.json') if (A/'FAILURE.json').exists() else None)
print(json.dumps(out))
