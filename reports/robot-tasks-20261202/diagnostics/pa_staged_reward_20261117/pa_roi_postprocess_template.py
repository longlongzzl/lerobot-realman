import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess

R=Path('/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2')
A=R/'artifacts'
V=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
report=json.loads((A/'ROI_RESULT.json').read_text())
assert report['ledger']['evaluation_completed']==15360 and report['ledger']['optimizer_attempted']==0
original=report['modes']['original']
video=json.loads((V/'artifacts/LIVE_GRID_LANES.json').read_text())
for now,previous in zip(original['lanes'],video['lanes']):
    assert all(now[k]==v for k,v in previous.items()), (now['tile'],set(previous))
assert len(original['lanes'])==len(video['lanes'])==16
script=base64.b64decode('__DRAW__')
result=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',script.decode('ascii'),str(A)],
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=60,
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',TMPDIR=str(R/'tmp')))
assert result.returncode==0,result.stderr
files={}
for n in ('CP3062_six_no_attempt_ROI.png','ROI_TRACE.npz'):
    content=(A/n).read_bytes()
    files[n]=dict(sha256=hashlib.sha256(content).hexdigest(),bytes=len(content))
print(json.dumps(dict(video_lane_results_exact=True,files=files)))

