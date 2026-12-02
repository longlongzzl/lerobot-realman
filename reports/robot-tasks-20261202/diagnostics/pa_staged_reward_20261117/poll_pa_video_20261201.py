from pathlib import Path
import json
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue');w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261201_r1');a=w/'artifacts'
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==w.name)
d=dict(status=j['status'],gpu=j.get('gpu'),steps=json.loads((w/'BUDGET.json').read_bytes())['evaluation_completed'])
for f in ('FAILURE.json','VIDEO.json','INITIAL_JAWS.json'):
 if (a/f).exists():d[f]=json.loads((a/f).read_bytes())
if (w/'run.log').exists():d['tail']=(w/'run.log').read_bytes()[-600:].decode(errors='replace')
print(json.dumps(d))



