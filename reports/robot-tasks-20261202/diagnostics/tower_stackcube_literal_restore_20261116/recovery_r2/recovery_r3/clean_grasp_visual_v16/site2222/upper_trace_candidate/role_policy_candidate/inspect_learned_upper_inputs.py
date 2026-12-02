from pathlib import Path
import os
import subprocess

root=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
code="""
from pathlib import Path
import json,numpy as np
files=sorted(Path('artifacts/native/camera').glob('inputs_1640_*.npz'))
rows=[]
for f in files:
    with np.load(f,allow_pickle=False) as z:
        row=dict(name=f.name,lanes=z['lanes'].tolist(),ticks=[int(z['tick'][0]),int(z['tick'][-1])],n=len(z['tick']))
        if not rows:row['arrays']={k:[list(z[k].shape),str(z[k].dtype)] for k in z.files}
        rows.append(row)
print(json.dumps(rows))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],cwd=root,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
if p.returncode:
    raise RuntimeError(p.stderr[-1200:])
print(p.stdout.strip())
