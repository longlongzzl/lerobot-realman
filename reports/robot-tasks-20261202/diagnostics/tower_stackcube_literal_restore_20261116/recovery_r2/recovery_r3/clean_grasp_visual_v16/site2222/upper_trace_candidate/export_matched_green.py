"""Export the deterministic continuation that actually reached the green block."""
from pathlib import Path
import base64
import hashlib
import json

base=Path('/data4/py')
work=base/'diag_tower_stage_sampled_credit_1640_2222_20261126'
with (base/'claude_queue/queue.jsonl').open() as stream:
    job=next(r for line in stream if (r:=json.loads(line))['id']==work.name)
assert job['status']=='completed' and job.get('exit_code')==0
art=work/'artifacts'
report=json.loads((art/'REPORT.json').read_bytes())
assert report['train_steps']==report['optimizer_updates']==0 and report['iteration']==1640
scene=next(s for s in report['scenes'] if s['seed']==47281 and s['mode']=='new_upper')
lane=scene['lane']
r=scene['rows'][lane]
assert lane==30 and r['handoff'] and r['first']['near25'] and not r['first']['grip3'] and not r['success']
clip=(art/scene['clip']).read_bytes()
digest=hashlib.sha256(clip).hexdigest()
assert digest==scene['clip_sha']
print(json.dumps(dict(media=base64.b64encode(clip).decode(),sha256=digest,frames=(r['end']+3)//4,
                      model=report['model'],handoff_control=r['handoff']['t'],first=r['first'],min_mm=r['min_mm'])))
