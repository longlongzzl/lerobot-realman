import os,subprocess
code="""import numpy as np,json
from pathlib import Path
p=Path('/home/lpy/claude_exp/pa_cp3062_approach_probe_22_20261126_r1/artifacts')
z=np.load(p/'APPROACH_TRACE.npz')
d=json.loads((p/'APPROACH_RESULT.json').read_text())
groups={'stalled':[2,6,12],'lift':[i for i,l in enumerate(d['lanes']) if l['lift']]}
out={}
for k,ids in groups.items():
 out[k]={}
 for name in ['object','neighbor','visible','object_rgb','neighbor_rgb']:
  a=z['probe_'+name][:3,ids]
  out[k][name]=np.round(a.mean(axis=0),5).tolist()
 out[k]['initial_lateral_error_cm']=np.linalg.norm(z['offset'][0,ids,:2],axis=-1).round(5).tolist()
 out[k]['early_cosine']=[]
 for i in ids:
  v=z['dxyz'][:24,i,:2].sum(axis=0)
  e=z['offset'][0,i,:2]
  out[k]['early_cosine'].append(float((v*e).sum()/max(np.linalg.norm(e)*np.linalg.norm(v),1e-12)))
print(json.dumps(out))"""
print(subprocess.check_output(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-Bc',code],env=dict(os.environ,OPENBLAS_NUM_THREADS='1')).decode().strip())
