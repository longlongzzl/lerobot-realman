import json
from pathlib import Path
W=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1')
A=W/'artifacts'
load=lambda p:json.loads(p.read_bytes())
q=W.parent/'dispatcher_ops16/queue.jsonl'
j=next(x for x in map(json.loads,q.read_bytes().splitlines()) if x['id']==W.name)
h=list(map(json.loads,(A/'health.jsonl').read_bytes().splitlines()))
def counts(hs):
 return dict(rounds=len(hs),actor=sum(x['actor_updates'] for x in hs),roi=sum(x['roi_updates'] for x in hs),critic=sum(x['critic_updates'] for x in hs),metrics={k:sum(x['training_metrics'][k] for x in hs) for k in ['episodes','ever_grasp','ever_lift','stable_lift_after_retry','no_monitored_attempt']})
ev=[load(p) for p in sorted(A.glob('eval_*.json'))]
b=load(W/'BUDGET.json')
print(json.dumps(dict(status=j['status'],reason=j.get('reason'),gpu=j.get('gpu'),training=b['training_completed'],budget=b['training_cap'],last=h[-1]['iteration'],since73=counts(h[73:]),recent=counts(h[-20:]),total=counts(h),last_value=max([x['iteration'] for x in h if x['critic_updates']] or [0]),lastkl=h[-1]['post_KL'],evaluations=[dict(steps=x['training_completed'],metrics=x['stats']) for x in ev],next_eval=next((min(50000000,i*5120) for i in load(W/'CONTRACT.json')['eval_rounds'] if i>ev[-1]['iteration']),None),failure=load(A/'FAILURE.json') if (A/'FAILURE.json').exists() else None)))
