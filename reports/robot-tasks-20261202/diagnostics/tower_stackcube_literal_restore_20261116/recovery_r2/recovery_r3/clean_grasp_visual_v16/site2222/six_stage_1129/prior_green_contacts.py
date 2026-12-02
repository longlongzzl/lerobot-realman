from pathlib import Path
import subprocess, os
worker="""
import numpy as np, json, hashlib
from pathlib import Path
def fields(folder,scene,key):
    p=folder/scene[key]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==scene[key+'_sha']
    with np.load(p,allow_pickle=False) as d:return dict(zip(d['fields'].tolist(),np.moveaxis(d['values'],-1,0)))
def count(group):
    f=Path('/data4/py/eval_tower_red_topple_2441_'+group+'_2222_20261127/artifacts')
    assert json.loads((f/'EVALUATION_RECEIPT.json').read_bytes())['passed']
    out=dict(episodes=0,after_lower_before_grip=0,touched_before_grip=0,red_only=0,blue_only=0,both=0,steps=0,upright=0)
    for s in json.loads((f/'REPORT.json').read_bytes())['scenes']:
        h=fields(f,s,'upper_trace');c=fields(f,s,'contact_ledger')
        for i,end in enumerate(s['original_episode_end_steps']):
            out['episodes']+=1
            upper=c['upper_role_before'][:end,i]>.5
            grip=h['grip'][:end,i]>.5
            before=upper & ~np.maximum.accumulate(upper & grip)
            red=before & (h['red_contact'][:end,i]>.5)
            blue=before & (h['blue_contact'][:end,i]>.5)
            touched=red|blue
            out['after_lower_before_grip']+=int(before.any())
            out['touched_before_grip']+=int(touched.any())
            out['red_only']+=int(red.any() and not blue.any())
            out['blue_only']+=int(blue.any() and not red.any())
            out['both']+=int(blue.any() and red.any())
            out['steps']+=int(touched.sum())
            out['upright']+=int((touched & (c['red_up_z'][:end,i]>=np.cos(np.pi/6))).sum())
    return out
print(json.dumps({g:count(g) for g in ('fixed','heldout')}))
"""
r=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker],capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
print(r.stdout.strip())
