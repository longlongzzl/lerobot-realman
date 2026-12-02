from pathlib import Path
import base64
import hashlib
import json

base=Path('/data4/py')
work=base/'diag_tower_own_home_roles_1640_2222_20261126'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next(r for r in map(json.loads,stream) if r['id']==work.name)
assert row['status']=='completed' and row['exit_code']==0
art=work/'artifacts'
report=json.loads((art/'REPORT.json').read_bytes())
assert report['model']==report['donor_model'] and report['train_steps']==report['optimizer_updates']==0
scene=next(s for s in report['scenes'] if s['mode']=='roles_lower_phase' and s['seed']==427661)
lane=scene['lane'];case=scene['rows'][lane]
assert lane==30 and 0<case['first']['base']<case['first']['grip3']<case['first']['lift10']
blob=(art/scene['clip']).read_bytes()
h=hashlib.sha256(blob).hexdigest();assert h==scene['clip_sha'] and len(blob)<4_000_000
print(json.dumps(dict(media=base64.b64encode(blob).decode(),sha=h,frames=(case['end']+3)//4,
    seed=scene['seed'],lane=lane,step=1640*12288,model=report['model'],case=case)))
