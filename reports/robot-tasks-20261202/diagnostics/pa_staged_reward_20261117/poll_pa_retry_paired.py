import json,time
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl/out');W=B/'pa_retry_paired_20261127_r1';Q=B/'dispatcher_ops16'
j=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==W.name)
out=dict(status=j['status'],gpu=j.get('gpu'),arms={},log=(W/'train.log').read_bytes()[-900:].decode('utf-8','replace') if (W/'train.log').exists() else None)
for arm in ('control','repair'):
 root=W/arm;a=root/'artifacts';c=json.loads((root/'BUDGET.json').read_text());d=dict(controls=c['training_completed'],eval=c['evaluation_completed'],health=[],evals=[])
 for f in sorted(a.glob('eval_*.json')):
  x=json.loads(f.read_text());d['evals'].append(dict(iteration=x['iteration'],stats=x['stats'],empty_commands=x['after_empty']))
 for f in ['SOURCE.json','FAILURE.json','RESULT.json']:
  if (a/f).is_file():d[f]=json.loads((a/f).read_text())
 if (a/'health.jsonl').exists():d['health']=[{k:x[k] for k in ('iteration','actor_updates','roi_updates','retry_samples','post_KL')} for x in map(json.loads,(a/'health.jsonl').read_bytes().splitlines())]
 out['arms'][arm]=d
print(json.dumps(out))
