import json
import os
import subprocess
from pathlib import Path
code="""
import numpy as np
import json
from pathlib import Path
schemas={}
for it in (984,1230,1394,1640,2050,2441):
    p=Path('/data4/py/eval_tower_green_postlift_%04d_fixed_2222_20261126/artifacts'%it)
    s=json.loads((p/'REPORT.json').read_bytes())['scenes'][0]
    with np.load(p/s['contact_ledger'],allow_pickle=False) as z:
        schemas[it]=z['fields'].tolist()
print(json.dumps(schemas))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,check=True)
print(p.stdout.strip())
