"""Read the two verified native episodes used in the green goal and red stability figure."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

base = Path('/data4/py')
slide = base / 'eval_tower_green_red_contact_0820_2222_20261127' / 'artifacts'
topple = base / 'eval_tower_green_postlift_1230_fixed_2222_20261126' / 'artifacts'
for folder in (slide, topple):
    receipt = json.loads((folder / 'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes'] == 256
    assert receipt['optimizer_steps'] == receipt['training_steps'] == 0

ledger = slide / 'RED_SUPPORT_AUDIT.json'
assert hashlib.sha256(ledger.read_bytes()).hexdigest() == 'e0e1b48cc1d08bb2b51c3a74845ca1fa5979b37d37ae5655693da4787b293304'
episode = json.loads(ledger.read_bytes())
assert episode['target_trace_max_error'] == 0 and len(episode['rows']) == 300
keys = ('t', 'xy_mm', 'z_mm', 'green_red_N', 'paid', 'ab', 'ca', 'red_deg', 'phase')
side = [{k:row[k] for k in keys} for row in episode['rows'] if 173 <= row['t'] <= 225]
assert side[210-173]['phase'] and not side[211-173]['phase']

worker = """
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
report = json.loads((folder / 'REPORT.json').read_bytes())
scene = next(s for s in report['scenes'] if s['seed'] == 30005)
lane = 4
assert scene['first_ticks']['carried_lower10'][lane] == 180 and scene['first_ticks']['carried_green_lift10'][lane] == 0
ledger = folder / scene['contact_ledger']
assert hashlib.sha256(ledger.read_bytes()).hexdigest() == scene['contact_ledger_sha']
with np.load(ledger, allow_pickle=False) as data:
    h = dict(zip(data['fields'].tolist(), np.moveaxis(data['values'], -1, 0)))
    rows = [dict(t=j+1, tilt=float(np.rad2deg(np.arccos(np.clip(h['red_up_z'][j,lane],-1,1)))),
        paid=float(h['paid'][j,lane]), lower=float(h['lower_reward'][j,lane]),
        upper=float(h['upper_reward'][j,lane])) for j in range(179,220)]
assert rows[19]['tilt'] < 30 < rows[20]['tilt']
print(json.dumps(rows))
"""
proc = subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python', '-B', '-c', worker, str(topple)],
    env={**os.environ, 'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'},
    text=True, capture_output=True, check=True, timeout=45)
print(json.dumps(dict(side=side, topple=json.loads(proc.stdout))))
