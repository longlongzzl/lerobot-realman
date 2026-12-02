"""Check the actual upper carry payment against table clearance and the red block's top face."""
import os
from pathlib import Path
import subprocess

worker = """
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def trace(folder, scene, key):
    path = folder / scene[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == scene[key + '_sha']
    with np.load(path, allow_pickle=False) as packed:
        return dict(zip(packed['fields'].tolist(), np.moveaxis(packed['values'], -1, 0)))


def check(folder):
    report = json.loads((folder / 'REPORT.json').read_bytes())
    receipt = json.loads((folder / 'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes'] == 256 and receipt['optimizer_steps'] == receipt['training_steps'] == 0
    cases = []
    worst_error = 0.
    for scene in report['scenes']:
        signal = trace(folder, scene, 'upper_trace')
        ledger = trace(folder, scene, 'contact_ledger')
        first = scene['first_ticks']
        for lane, end in enumerate(scene['original_episode_end_steps']):
            chronological = [first[key][lane] for key in (
                'red_grasp3', 'red_lift10', 'carried_lower10', 'carried_green_grasp3', 'carried_green_lift10')]
            if not all(chronological) or chronological != sorted(chronological):
                continue
            lift = chronological[-1]
            s = {k:v[lift:end, lane] for k,v in signal.items()}
            p = {k:v[lift:end, lane] for k,v in ledger.items()}
            far = s['xy'] >= .02
            use = (s['active']>.5) & (s['grip']>.5) & (s['supported']>.5) & (s['top_pose']<.5) & far
            bottom = s['clearance']
            assert np.all(bottom <= p['green_z'] - .015 + 5e-6)
            top_face_center = p['red_z'] + .020 * p['red_up_z']
            gap = bottom - top_face_center
            low_table = bottom <= .04
            predicted = 3 + 2*(1-np.tanh(5*np.hypot(s['xy'], .030-s['z']))) - low_table.astype(float)
            if use.any():
                error = float(np.max(np.abs(predicted[use]-p['upper_reward'][use])))
                assert error < 2e-5, (scene['seed'], lane, error)
                worst_error = max(worst_error, error)
            below_without_debit = use & (gap<0) & ~low_table
            close_side = below_without_debit & (s['xy'] <= np.sqrt(2)*(.020+.015))
            cases.append(dict(seed=scene['seed'],lane=lane,far_held=int(use.sum()),
                table_debit=int((use&low_table).sum()),below_red_top=int((use&(gap<0)).sum()),
                below_without_debit=int(below_without_debit.sum()),below_in_horizontal_range=int(close_side.sum()),
                min_gap_without_debit_mm=float(1000*gap[below_without_debit].min()) if below_without_debit.any() else None))
    fields=('far_held','table_debit','below_red_top','below_without_debit','below_in_horizontal_range')
    return dict(ordered_lifts=len(cases),max_reconstruction_error=worst_error,
        controls={key:sum(row[key] for row in cases) for key in fields},
        episodes={key:sum(row[key]>0 for row in cases) for key in fields},rows=cases)


print(json.dumps({p.parent.name:check(p) for p in map(Path,sys.argv[1:])}))
"""
base = Path('/data4/py')
folders = [base / ('eval_tower_green_postlift_%04d_fixed_2222_20261126' % it) / 'artifacts' for it in (1230,1394,1640,2441)]
out = subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker,*map(str,folders)],
    env={**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'},
    capture_output=True, text=True, timeout=60)
if out.returncode:
    raise RuntimeError(out.stderr[-1600:])
print(out.stdout.strip())
