import os,subprocess
from pathlib import Path
w=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
code="""
from pathlib import Path
import hashlib,json,numpy as np
task=Path.cwd()
rep=json.loads(Path('/data4/py/eval_tower_ref_roles_2441_fixed_2222_20261126/artifacts/REPORT.json').read_bytes())
s=next(x for x in rep['scenes'] if x['seed']==30002)
with np.load(task/'artifacts/native/camera/inputs_2441_30002.npz',allow_pickle=False) as z:
    assert z['tick'][0] in (0,1)
    lanes=z['lanes']
    cameras=[hashlib.sha256(x.tobytes()).hexdigest()==s['first_rgb_sha256'][i] for i,x in zip(lanes,z['rgb'][0])]
    delta=np.abs(z['action'][0]-np.asarray(s['first_actions'])[lanes])
    print(json.dumps(dict(lanes=lanes.tolist(),same_initial_rgb=cameras,maximum_action_error=delta.max(1).tolist())))
"""
r=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],cwd=w,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=50)
if r.returncode:raise RuntimeError(r.stderr[-1100:])
print(r.stdout)
