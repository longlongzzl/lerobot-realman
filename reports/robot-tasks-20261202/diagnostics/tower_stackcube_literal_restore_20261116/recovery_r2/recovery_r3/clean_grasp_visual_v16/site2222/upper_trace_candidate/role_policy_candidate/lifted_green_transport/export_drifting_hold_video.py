"""Export the selected native episode only after comparing its full trajectory to the fixed run."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess

base = Path('/data4/py')
original = base / 'eval_tower_green_postlift_2050_fixed_2222_20261126' / 'artifacts'
video = base / 'eval_tower_green_drifting_2050_fixed_2222_20261127' / 'artifacts'
for path,count in [(original,256),(video,160)]:
    receipt = json.loads((path/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes']==count and receipt['optimizer_steps']==receipt['training_steps']==0
worker = """
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

a,b = (Path(x) for x in sys.argv[1:])
ra,rb = (json.loads((x/'REPORT.json').read_bytes()) for x in (a,b))
assert ra['model']==rb['model'] and ra['iteration']==rb['iteration']==2050
maximum=0.
for old,new in zip(ra['scenes'],rb['scenes']):
    assert old['seed']==new['seed'] and old['first_rgb_sha256']==new['first_rgb_sha256']
    assert old['first_ticks']==new['first_ticks'] and old['success_flags']==new['success_flags']
    for field in ('upper_trace','contact_ledger'):
        files=[folder/sc[field] for folder,sc in [(a,old),(b,new)]]
        for path,sc in zip(files,(old,new)):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sc[field+'_sha']
        with np.load(files[0],allow_pickle=False) as x, np.load(files[1],allow_pickle=False) as y:
            assert np.array_equal(x['fields'],y['fields'])
            maximum=max(maximum,float(np.abs(x['values']-y['values']).max()))
assert maximum<2e-5
sc=rb['scenes'][-1]
assert sc['seed']==30005 and sc['lane']==22 and sc['first_ticks']['carried_green_lift10'][22]==156
assert sc['original_episode_end_steps'][22]==300 and not sc['success_flags'][22]
with np.load(b/sc['upper_trace'],allow_pickle=False) as z:
    h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    assert ((h['active'][155:,22]>.5)&(h['grip'][155:,22]>.5)&(h['supported'][155:,22]>.5)).all()
print(json.dumps(dict(maxdiff=maximum,clips=sc['clip'],sha=sc['clip_sha256'],first={k:v[22] for k,v in sc['first_ticks'].items()})))
"""
result = subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker,str(original),str(video)],
    capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=60)
if result.returncode:
    raise RuntimeError(result.stderr[-1500:])
checked = json.loads(result.stdout)
movie=(video/checked['clips']).read_bytes()
assert hashlib.sha256(movie).hexdigest()==checked['sha']
print(json.dumps(dict(media=base64.b64encode(movie).decode(),seed=30005,lane=22,iteration=2050,steps=25190400,
    sha256=checked['sha'],full=False,ordered=False,frames=75,first_ticks=checked['first'],held_controls=145,
    max_replay_error=checked['maxdiff'],reproduced_episodes=160)))
