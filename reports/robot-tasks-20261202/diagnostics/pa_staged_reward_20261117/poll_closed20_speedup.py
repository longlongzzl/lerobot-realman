from pathlib import Path
import json,os,time,sys,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2'
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==jid);w=Path(j['workdir']);a=w/'artifacts'
import statistics
new=w.parent/'pa_closed20_batched_ledger_7009_20261130_r1';dest=new/'artifacts'
switch=read(new/'SWITCH.json')
result=dict(switch=switch,original_iter=read(a/'HEALTH.json')['iteration'],original_controls=read(w/'BUDGET.json')['training_completed'])
row=next((x for x in rows if x['id']==new.name),{})
result.update(status=row.get('status'),gpu=row.get('gpu'))
if (new/'BUDGET.json').exists():result['steps']=read(new/'BUDGET.json')['training_completed']
for f in ['RESUMED.json','FAILURE.json']:
 if (dest/f).exists():result[f]=read(dest/f)
if (dest/'RESUMED.json').exists():
 it=read(dest/'RESUMED.json')['iteration'];hs=list(map(json.loads,(dest/'health.jsonl').read_bytes().splitlines()))
 pre=[h for h in hs if h['iteration']<=it][-20:];post=[h for h in hs if h['iteration']>it]
 result.update(before=statistics.mean(h['seconds'] for h in pre),new_rounds=[(h['iteration'],round(h['seconds'],2),h['actor_updates'],round(h['post_KL'],4)) for h in post[-6:]],post_count=len(post))
if (new/'train.log').exists() and not (dest/'RESUMED.json').exists():result['tail']=(new/'train.log').read_bytes()[-600:].decode(errors='replace')
print(json.dumps(result))

