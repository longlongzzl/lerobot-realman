from pathlib import Path
import os,subprocess
code="""
import numpy as np,json
from pathlib import Path
r=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1/artifacts/native')
with np.load(r/'camera/inputs_0410_30002.npz',allow_pickle=False) as f:
    i=int(np.where(f['lanes']==0)[0].item())
    print(json.dumps(dict(t=f['tick'].tolist(),q=f['state'][:,i,:8].tolist(),jaw=f['action'][:,i,7].tolist())))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
if p.returncode:raise RuntimeError(p.stderr.decode()[-500:])
print(p.stdout.decode().strip())
