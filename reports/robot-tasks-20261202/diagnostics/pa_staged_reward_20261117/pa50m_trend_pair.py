from pathlib import Path
import json,datetime
W=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1')
A=W/'artifacts'
h=list(map(json.loads,(A/'health.jsonl').read_bytes().splitlines()))
def stats(h):
 m=[x['training_metrics'] for x in h]
 return dict(steps=h[-1]['training_completed'],rounds=len(m),n=sum(x['episodes'] for x in m),tries=sum(x['episodes']-x['no_monitored_attempt'] for x in m),grasp=sum(x['ever_grasp'] for x in m),lift=sum(x['ever_lift'] for x in m),actor=sum(x['actor_updates'] for x in h),critic=sum(x['critic_updates'] for x in h))
blocks=[stats(h[i:i+200]) for i in range(0,len(h),200)]
e=[json.loads(p.read_text()) for p in sorted(A.glob('eval_*.json'))]
def ids(e,flag):
 return {(x['seed'],x['tile'],x['model_id']) for x in e['lanes'] if flag(x)}
def allids(e):return ids(e,lambda x:True)
best=next(x for x in e if x['training_completed']==8002560)
latest=e[-1]
gr=lambda e:ids(e,lambda x:x['ever_grasp'])
last=latest['stats']
print(json.dumps(dict(blocks=blocks,recent200=stats(h[-200:]),previous200=stats(h[-400:-200]),fixed=[(x['training_completed'],x['stats']['ever_grasp'],x['stats']['episodes']-x['stats']['no_monitored_attempt'],x['stats']['ever_lift']) for x in e[-5:]],best_vs_latest=dict(shared=len(allids(best)&allids(latest)),kept=list(gr(best)&gr(latest)),lost=list(gr(best)-gr(latest)),gained=list(gr(latest)-gr(best))),latest_stats=last)))

