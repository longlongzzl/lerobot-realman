import base64
import hashlib
import json
from pathlib import Path

base=Path('/data4/py')
work=base/'eval_tower_sixstage_ppo_final_movie_2222_20261201_r1'
art=work/'artifacts'
receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['optimizer_steps']==receipt['training_steps']==0
r=json.loads((art/'REPORT.json').read_bytes())
assert r['model']=='48811d8c8ebf6c2e9c08246a5051ba97170248ed5b25607597ff6100918c21a1' and r['iteration']==2441
s=max(r['scenes'],key=lambda sc:tuple(sc['clip_criteria']))
m=(art/s['clip']).read_bytes()
assert hashlib.sha256(m).hexdigest()==s['clip_sha256']
lane=s['lane']
first={key:values[lane] for key,values in s['first_ticks'].items()}
print(json.dumps(dict(first_ticks=first,media=base64.b64encode(m).decode(),model=r['model'],iteration=r['iteration'],steps=r['iteration']*12288,seed=s['seed'],lane=lane,criteria=s['clip_criteria'],ordered=s['clip_criteria'][0],sha256=s['clip_sha256'],frames=(s['original_episode_end_steps'][lane]+3)//4,full=s['success_flags'][lane],lower=s['physical_quality']['placement10_flags'][lane][0],lower_end=s['physical_quality']['placement_end_flags'][lane][0])))

