from pathlib import Path
import json,hashlib,base64
art=Path('/data4/py/eval_tower_pad_closure_physics_2222_20261201_r3/artifacts')
r=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
assert r['passed'] and r['training_steps']==r['optimizer_steps']==0
report=json.loads((art/'REPORT.json').read_bytes());assert report['model']=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
d={}
for s in report['scenes']:
    mode=s['closure_probe']['mode']
    if mode not in ('red','natural'):continue
    lane=s['lane'];raw=(art/s['clip']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==s['clip_sha256']
    d[mode]=dict(sha=s['clip_sha256'],seed=s['seed'],lane=lane,frames=(s['original_episode_end_steps'][lane]+3)//4,first_ticks={n:a[lane] for n,a in s['first_ticks'].items()},media=base64.b64encode(raw).decode())
print(json.dumps(d))

