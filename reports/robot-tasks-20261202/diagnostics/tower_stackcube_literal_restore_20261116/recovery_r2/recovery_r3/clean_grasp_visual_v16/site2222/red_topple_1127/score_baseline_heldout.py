"""Measure the frozen baseline on the exact fixed scenes used for comparison."""
import json
from pathlib import Path
import os
import subprocess

worker = """
from pathlib import Path
import hashlib
import json
import numpy as np

folder = Path('/data4/py/eval_tower_red_topple_baseline_2441_heldout_2222_20261127/artifacts')
report = json.loads((folder/'REPORT.json').read_bytes())
total = dict(episodes=0, recorded_lowers=0, toppled_recorded=0, ordered_lowers=0, toppled_ordered=0,
             toppled_ticks=0, upright_after_release=0, tilt_before_release=0, ordered_green_lifts=0, full=0)
for scene in report['scenes']:
    path = folder / scene['contact_ledger']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['contact_ledger_sha']
    with np.load(path, allow_pickle=False) as z:
        col = dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    for lane,end in enumerate(scene['original_episode_end_steps']):
        first=scene['first_ticks']
        phase=col['lower_phase_after'][:end,lane]>.5
        latch=col['upper_role_before'][:end,lane]>.5
        # The pre-action copy is one step behind the post-control observation.
        count=0
        observed=np.zeros(end,dtype=bool)
        ready=False
        for t,placed in enumerate(phase):
            count=count+1 if placed else 0
            ready=ready or count>=10
            observed[t]=ready
        assert np.array_equal(latch[1:],observed[:-1])
        tilt=col['red_up_z'][:end,lane] < np.cos(np.pi/6)
        paid=tilt & observed
        total['episodes']+=1
        total['recorded_lowers']+=int(observed.any())
        total['toppled_recorded']+=int(paid.any())
        total['toppled_ticks']+=int(paid.sum())
        total['upright_after_release']+=int((~tilt & observed).sum())
        total['tilt_before_release']+=int((tilt & ~observed).sum())
        gr,li,lo,gg,gl=[first[k][lane] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
        ordered=0<gr<=li<=lo
        total['ordered_lowers']+=int(ordered)
        total['toppled_ordered']+=int(ordered and tilt[lo-1:].any())
        total['ordered_green_lifts']+=int(ordered and lo<=gg<=gl)
        total['full']+=int(scene['success_flags'][lane])
original=Path('/data4/py/eval_tower_green_postlift_2441_heldout_2222_20261126/artifacts')
prior=json.loads((original/'REPORT.json').read_bytes())
receipt=json.loads((folder/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0
assert report['model']==prior['model'] and total['episodes']==256
assert len(report['scenes'])==len(prior['scenes'])==8
for current, frozen in zip(report['scenes'], prior['scenes']):
    for key in ('seed','original_episode_end_steps','first_rgb_sha256','first_actions','first_ticks','success_flags'):
        assert current[key]==frozen[key],key
    for key in ('placement10_flags','placement_end_flags','stable_lift4cm10_flags'):
        assert current['physical_quality'][key]==frozen['physical_quality'][key],key
print(json.dumps(dict(model=report['model'],seeds=[s['seed'] for s in report['scenes']],counts=total)))
"""
py='/data4/py/baseline_validation_22/venv/bin/python'
p=subprocess.run([py,'-B','-c',worker],capture_output=True,text=True,timeout=65,
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'))
if p.returncode:
    raise RuntimeError(p.stderr)
print(p.stdout.strip())
