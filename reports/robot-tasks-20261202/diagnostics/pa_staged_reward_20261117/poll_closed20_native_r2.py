from pathlib import Path
import json,sys
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']=='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2');w=Path(j['workdir']);a=w/'artifacts';r=lambda p:json.loads(p.read_bytes())
data=dict(status=j['status'],gpu=j.get('gpu'),reason=j.get('reason'),controls=r(w/'BUDGET.json')['training_completed'])
for p in ['INITIALIZATION.json','RESET.json','FAILURE.json','HEALTH.json']:
 if (a/p).exists():
  d=r(a/p);data[p]=d if p!='HEALTH.json' else {k:d.get(k) for k in ['iteration','actor_updates','training_completed','natural_start_metrics','closed_start_metrics']}
if (w/'train.log').exists():data['log']=(w/'train.log').read_bytes()[-750:].decode(errors='replace')
print(json.dumps(data))
