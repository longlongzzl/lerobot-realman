"""Use synchronized, already recorded contacts to characterize bottom-layer losses after handoff."""
from pathlib import Path
import json
import os
import subprocess

code = """
import hashlib
import json
from pathlib import Path
import numpy as np

art=Path('/data4/py/diag_tower_reference_release_roles_1640_2222_20261126/artifacts')
report=json.loads((art/'REPORT.json').read_bytes())
assert (art/'TEARDOWN_READY.json').is_file() and report['optimizer_updates']==0
scenes={(s['seed'],s['mode']):s for s in report['scenes']}
losses=[]
gains=[]
stable_both=unstable_both=0
for seed in sorted({seed for seed,_ in scenes}):
    original=scenes[seed,'new_upper']
    changed=scenes[seed,'release_roles']
    geo=art/changed['geometry']
    assert hashlib.sha256(geo.read_bytes()).hexdigest()==changed['geometry_sha']
    with np.load(geo,allow_pickle=False) as z:
        fields=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    for lane,(before,after) in enumerate(zip(original['rows'],changed['rows'])):
        if not (before['first']['base'] and after['first']['base']):
            continue
        if before['end_base']==after['end_base']:
            stable_both+=bool(after['end_base'])
            unstable_both+=not after['end_base']
            continue
        if after['end_base']:
            gains.append([seed,lane])
            continue
        end=after['end']
        start=after['first']['base']
        h={k:v[:end,lane]>.5 for k,v in fields.items()}
        last=int(np.flatnonzero(h['supported'])[-1])
        assert start<=last+1<end
        section=slice(max(start-1,last-4),min(last+6,end))
        post=slice(start,end)
        losses.append(dict(seed=seed,lane=lane,first_base=start,last_supported=last+1,
            terminal_unsupported_controls=end-last-1,ever_lost_geometry=bool(after['first']['lost']),
            red_touch_near_last_support=bool(h['finger_red'][section].any()),
            blue_touch_near_last_support=bool(h['finger_blue'][section].any()),
            red_grasp_near_last_support=bool(h['red_clean'][section].any()),
            red_grasp_after_handoff=bool(h['red_clean'][post].any()),
            green_grasp3=bool(after['first']['grip3']),green_lift10=bool(after['first']['lift10'])))
keys=['ever_lost_geometry','red_touch_near_last_support','blue_touch_near_last_support','red_grasp_near_last_support','red_grasp_after_handoff','green_grasp3','green_lift10']
print(json.dumps(dict(stable_both=stable_both,unstable_both=unstable_both,gains=gains,losses=losses,
    counts={k:sum(r[k] for r in losses) for k in keys})))
"""
run=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
    capture_output=True,text=True,timeout=40)
if run.returncode:
    raise RuntimeError(run.stderr[-1400:])
print(run.stdout.strip())
