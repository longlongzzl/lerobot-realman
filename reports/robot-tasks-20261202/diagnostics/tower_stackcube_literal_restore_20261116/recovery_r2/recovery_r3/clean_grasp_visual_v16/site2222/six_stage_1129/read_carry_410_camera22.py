from pathlib import Path
import subprocess,os
code="""
import numpy as np,json
from pathlib import Path
n=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1/artifacts/native')
p=n/'camera'/'inputs_0410_30002.npz'
with np.load(p,allow_pickle=False) as v:
    a=v['action'][:,:,-1];m=v['active'].astype(bool)
    x=a[m]
    print(json.dumps(dict(lanes=v['lanes'].tolist(),samples=int(m.sum()),raw_percentiles=np.quantile(x,[0,.5,1]).tolist(),max_per_lane=[float(a[:,i][m[:,i]].max()) for i in range(a.shape[1])],fraction_close_half=float((x>0).mean()))))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
if p.returncode:raise RuntimeError(p.stderr.decode()[-700:])
print(p.stdout.decode().strip())
