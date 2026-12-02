from pathlib import Path
import os,subprocess
code="""
from pathlib import Path
from collections import Counter
import hashlib,json,numpy as np
art=Path('/data4/py/diag_tower_sample_upper_1640_2222_20261126/artifacts')
rep=json.loads((art/'REPORT.json').read_bytes())
counts=Counter();controls=Counter()
for sc in rep['scenes']:
    p=art/sc['trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==sc['sha']
    with np.load(p,allow_pickle=False) as z:h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    active=h['active']>.5;lower=h['lower']>.5;pose=h['top_pose']>.5;load=h['top_load']>.5;held=h['green_grip']>.5
    for key,v in dict(raw_top_pose=pose,raw_top_force=load,lower_and_top_pose=lower&pose,
                      held_at_supported_pose=lower&pose&held,loaded_at_supported_pose=lower&pose&load,
                      any_supported_xy20_held=(h['xy']<=.02)&lower&held,success=h['success']>.5).items():
        v=v&active;counts[key]+=int(v.any(0).sum());controls[key]+=int(v.sum())
print(json.dumps(dict(episodes=1024,episode_counts=dict(counts),controls=dict(controls))))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],
    capture_output=True,text=True,timeout=75,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr[-1400:])
print(p.stdout.strip())
