"""Compare the two trained policies on identical original HOME reset lanes."""
import json
import os
import subprocess

worker="""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path('/data4/py')
def rows(name):
    folder=root/name/'artifacts'
    assert json.loads((folder/'EVALUATION_RECEIPT.json').read_bytes())['passed']
    report=json.loads((folder/'REPORT.json').read_bytes())
    outcomes={}
    for scene in report['scenes']:
        path=folder/scene['contact_ledger']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['contact_ledger_sha']
        with np.load(path,allow_pickle=False) as data:
            values=dict(zip(data['fields'].tolist(),np.moveaxis(data['values'],-1,0)))
        for i,end in enumerate(scene['original_episode_end_steps']):
            f=scene['first_ticks']
            grip,lift,place,green_grip,green_lift=[f[k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
            legal=0<grip<=lift<=place
            tilt=(values['red_up_z'][:end,i]<np.cos(np.pi/6)) & (np.arange(end)+1>=place)
            tipped=bool(legal and np.any(tilt))
            outcomes[scene['seed'], i]=(legal,tipped,bool(legal and place<=green_grip<=green_lift),bool(scene['success_flags'][i]))
    return outcomes
def compare(old,new):
    left,right=rows(old),rows(new)
    assert left.keys()==right.keys() and len(left)==256
    common=[k for k in left if left[k][0] and right[k][0]]
    return dict(both_completed_lower=len(common),old_only_topple=sum(left[k][1] and not right[k][1] for k in common),
                new_only_topple=sum(not left[k][1] and right[k][1] for k in common),both_topple=sum(left[k][1] and right[k][1] for k in common),
                neither_toppled=sum(not left[k][1] and not right[k][1] for k in common))
result={}
for group,base in [('fixed','eval_tower_green_postlift_2441_fixed_2222_20261126'),('heldout','eval_tower_red_topple_baseline_2441_heldout_2222_20261127')]:
    result[group]=compare(base,'eval_tower_red_topple_2441_'+group+'_2222_20261127')
print(json.dumps(result))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker],capture_output=True,text=True,timeout=75,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr[-1500:])
print(p.stdout.strip())
