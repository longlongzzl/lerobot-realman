"""Measure motion of green and its red support during each first natural uninterrupted hold."""
import os
import subprocess

worker = """
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def read(scene, folder, key):
    path = folder / scene[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == scene[key + '_sha']
    with np.load(path, allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(), np.moveaxis(z['values'], -1, 0)))


def analyze(it):
    folder = Path('/data4/py') / ('eval_tower_green_postlift_%04d_fixed_2222_20261126' % it) / 'artifacts'
    rep = json.loads((folder / 'REPORT.json').read_bytes())
    receipt = json.loads((folder / 'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes']==256 and receipt['optimizer_steps']==receipt['training_steps']==0
    rows = []
    for sc in rep['scenes']:
        h = read(sc,folder,'upper_trace')
        p = read(sc,folder,'contact_ledger')
        for i,end in enumerate(sc['original_episode_end_steps']):
            f = [sc['first_ticks'][key][i] for key in (
                'red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
            if not all(f) or f!=sorted(f):
                continue
            j = f[-1]-1
            held = (h['grip'][j:end,i]>.5) & (h['supported'][j:end,i]>.5) & (h['active'][j:end,i]>.5)
            assert held[0]
            exits = np.flatnonzero(~held)
            stop = j + int(exits[0]) if len(exits) else end
            sl = slice(j,stop)
            def position(label):
                return 1000*np.column_stack([p[label+'_'+dim][sl,i] for dim in 'xy'])
            g,r = position('green'),position('red')
            xy = np.linalg.norm(g-r,axis=1)
            assert np.max(np.abs(xy-1000*h['xy'][sl,i])) < .0001
            red_drift = np.linalg.norm(r-r[0],axis=1)
            green_drift = np.linalg.norm(g-g[0],axis=1)
            rows.append(dict(seed=sc['seed'],lane=i,lift=f[-1],controls=len(held[:stop-j]),
                exit='end' if stop==end else ('base' if h['supported'][stop,i]<.5 else 'grip'),
                start_mm=float(xy[0]),best_mm=float(xy.min()),end_mm=float(xy[-1]),
                best_gain_mm=float(xy[0]-xy.min()),end_gain_mm=float(xy[0]-xy[-1]),
                max_green_shift_mm=float(green_drift.max()),max_target_shift_mm=float(red_drift.max()),
                xy_path_mm=float(np.linalg.norm(np.diff(g,axis=0),axis=1).sum()),
                start_z_error_mm=float(1000*h['z'][j,i]),max_z_error_mm=float(1000*h['z'][sl,i].max()),
                last_z_error_mm=float(1000*h['z'][stop-1,i]),
                first_post_lift_paid=float(p['paid'][j+1,i]) if j+1<stop else None,
                last_paid=float(p['paid'][stop-1,i]),first_post_lift_upper=float(p['upper_reward'][j+1,i]) if j+1<stop else None,
                last_upper=float(p['upper_reward'][stop-1,i]),min_lower_during_hold=float(p['lower_reward'][sl,i].min()),
                start_jaw=float(h['jaw'][j,i]),last_held_jaw=float(h['jaw'][stop-1,i]),
                following_jaw=float(h['jaw'][stop,i]) if stop<end else None))
    return dict(model=rep['model'],n=len(rows),within1mm_drift=sum(x['max_target_shift_mm']<1 for x in rows),
        inward5=sum(x['best_gain_mm']>=5 for x in rows),inward10=sum(x['best_gain_mm']>=10 for x in rows),
        end_further5=sum(x['end_gain_mm'] < -5 for x in rows),rows=rows)


print(json.dumps({str(it):analyze(it) for it in (1394,1640,2050)}))
"""
r=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker],
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
    capture_output=True,text=True,timeout=60)
if r.returncode:
    raise RuntimeError(r.stderr[-1600:])
print(r.stdout.strip())
