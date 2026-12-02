from pathlib import Path
import os,subprocess
code="""
import base64,hashlib,io,json,numpy as np
from pathlib import Path
w=Path('/home/lpy/claude_exp/eval_tower_cp0410_carry_pad_height_22_20261201_r1');a=w/'artifacts'
r=json.loads((a/'NATIVE_REPORT.json').read_bytes());assert r['passed'] and r['training_steps']==r['optimizer_steps']==0 and json.loads((a/'SIM_RESULT_VERIFIED.json').read_bytes())['weights_unchanged']
report=json.loads((a/'REPORT.json').read_bytes());scene=next(s for s in report['scenes'] if s['seed']==30002)
with np.load(a/'geometry.npz',allow_pickle=False) as data:
    lane=data['values'][:,0];assert lane.shape==(300,63)
    out=io.BytesIO();np.savez_compressed(out,lane=lane,ref=data['ref_state'],replay=data['state'],ref_action=data['ref_action'])
b=out.getvalue()
print(json.dumps(dict(report=scene['match'],model=report['model'],it=report['iteration'],sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode())))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr.decode()[-1100:])
print(p.stdout.decode().strip())
