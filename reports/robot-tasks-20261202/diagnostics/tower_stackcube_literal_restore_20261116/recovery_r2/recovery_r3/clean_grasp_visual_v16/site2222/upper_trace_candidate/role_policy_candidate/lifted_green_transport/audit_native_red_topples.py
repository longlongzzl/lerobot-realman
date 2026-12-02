"""Read the phase, contacts and actual rewards around each first post-stack overturn."""
import json
import os
from pathlib import Path
import subprocess

root = Path('/data4/py')
worker = """
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def ledger(folder, scene, name):
    path = folder / scene[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == scene[name + '_sha']
    with np.load(path, allow_pickle=False) as data:
        return dict(zip(data['fields'].tolist(), np.moveaxis(data['values'], -1, 0)))


def audit(folder):
    report = json.loads((folder / 'REPORT.json').read_bytes())
    receipt = json.loads((folder / 'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes'] == 256
    assert receipt['training_steps'] == receipt['optimizer_steps'] == 0
    cases = []
    completed_lowers = 0
    for scene in report['scenes']:
        payment = ledger(folder, scene, 'contact_ledger')
        trace = ledger(folder, scene, 'upper_trace')
        first = scene['first_ticks']
        for lane, end in enumerate(scene['original_episode_end_steps']):
            times = [first[name][lane] for name in (
                'red_grasp3', 'red_lift10', 'carried_lower10', 'carried_green_grasp3', 'carried_green_lift10')]
            if not all(times[:3]) or sorted(times[:3]) != times[:3]:
                continue
            completed_lowers += 1
            start = times[2] - 1
            tilted = np.flatnonzero(payment['red_up_z'][start:end, lane] < np.cos(np.pi / 6)) + start
            if not len(tilted):
                continue
            impact = int(tilted[0])
            supported = trace['supported'][start:impact + 1, lane] > .5
            assert supported[0] and not supported[-1]
            last_supported = start + int(np.flatnonzero(supported)[-1])
            window = slice(last_supported, impact + 1)
            ordered_grip = 0 < times[2] <= times[3] <= impact + 1
            ordered_lift = ordered_grip and 0 < times[3] <= times[4] <= impact + 1
            red_touch = trace['red_contact'][window, lane] > .5
            green_touch = payment['green_red_N'][window, lane] > .05
            green_held = trace['grip'][window, lane] > .5
            assert np.all(payment['upper_reward'][tilted, lane] == 0)
            assert np.all(payment['lower_phase_after'][tilted, lane] < .5)
            cases.append(dict(seed=scene['seed'], lane=lane, lower_tick=times[2],
                last_supported_tick=last_supported + 1, first_tilt_tick=impact + 1,
                green_grip_before=ordered_grip, green_lift_before=ordered_lift,
                gripper_red_contact=bool(red_touch.any()), green_red_contact=bool(green_touch.any()),
                held_green_red_contact=bool((green_touch & green_held).any()),
                red_gripper_last5=bool(trace['red_contact'][max(start, impact - 4):impact + 1, lane].any()),
                green_red_last5=bool((payment['green_red_N'][max(start, impact - 4):impact + 1, lane] > .05).any()),
                tilt_ticks=len(tilted), at_tilt_reward=float(payment['paid'][impact, lane])))
    flags = ('green_grip_before', 'green_lift_before', 'gripper_red_contact', 'green_red_contact',
        'held_green_red_contact', 'red_gripper_last5', 'green_red_last5')
    return dict(ordered_lower=completed_lowers, toppled=len(cases),
        tilt_ticks=sum(item['tilt_ticks'] for item in cases),
        counts={flag:sum(item[flag] for item in cases) for flag in flags}, rows=cases)


results = {p.parent.name:audit(p) for p in map(Path, sys.argv[1:])}
print(json.dumps(results))
"""
folders = [root / ('eval_tower_green_postlift_%04d_fixed_2222_20261126' % it) / 'artifacts'
           for it in (1230, 1394, 1640, 2441)]
p = subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python', '-B', '-c', worker, *map(str, folders)],
                   capture_output=True, text=True, timeout=100,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
if p.returncode:
    raise RuntimeError(p.stderr[-1600:])
print(p.stdout.strip())
