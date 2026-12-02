import base64,hashlib,json
from pathlib import Path
a=Path('/data4/py/eval_tower_green_postlift_0984_fixed_2222_20261126/artifacts')
rec=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
assert rec['passed'] and rec['episodes']==256 and rec['training_steps']==rec['optimizer_steps']==0
rep=json.loads((a/'REPORT.json').read_bytes())
s=next(s for s in rep['scenes'] if s['seed']==30005)
i=s['lane']
assert i==21 and s['first_ticks']['carried_green_lift10'][i]>0
m=(a/s['clip']).read_bytes()
assert hashlib.sha256(m).hexdigest()==s['clip_sha256']
print(json.dumps(dict(media=base64.b64encode(m).decode('ascii'),sha256=s['clip_sha256'],seed=s['seed'],lane=i,full=s['success_flags'][i],
    ordered=bool(s['first_ticks']['carried_full20'][i]),iteration=rep['iteration'],steps=rep['iteration']*12288,
    frames=(s['original_episode_end_steps'][i]+3)//4)))
