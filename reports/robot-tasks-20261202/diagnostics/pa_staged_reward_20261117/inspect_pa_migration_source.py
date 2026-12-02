from pathlib import Path
import json
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_closed20_batched_ledger_7009_20261130_r1')
h=json.loads((w/'artifacts/HEALTH.json').read_bytes())
print(h['iteration'],h['training_completed'],h['seconds'])
print((w/'train.py').read_text()[(w/'train.py').read_text().index(' best='):][:2200])

