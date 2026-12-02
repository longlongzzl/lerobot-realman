"""Check the actual paid carry rewards against the red target during autonomous green lifts."""
import os
import subprocess

code = """
from pathlib import Path
import hashlib,json
import numpy as np
art=Path('/data4/py/diag_tower_reference_release_roles_1640_2222_20261126/artifacts')
report=json.loads((art/'REPORT.json').read_bytes())
assert report['train_steps']==report['optimizer_updates']==0
def signals(s,key,sha):
    path=art/s[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==s[sha]
    with np.load(path,allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
rows=[]
for s in report['scenes']:
    if s['mode']!='release_roles':continue
    g=signals(s,'geometry','geometry_sha')
    m=signals(s,'trace','trace_sha')
    for i,case in enumerate(s['rows']):
        if not case['first']['lift10']:continue
        t=case['first']['lift10']-1
        high=(g['green_bottom'][:,i]>.04)&(g['clean_green'][:,i]>.5)&(g['supported'][:,i]>.5)
        high&=(g['active'][:,i]>.5)&(g['top_pose'][:,i]<.5)
        assert high[t]
        indices=np.arange(t,case['end'])
        stop=next((n for n,j in enumerate(indices) if not high[j]),len(indices))
        indices=indices[:stop]
        distance=np.hypot(g['target_xy'][indices,i],g['target_z'][indices,i])
        got=m['reward'][indices,i]
        expected=(13.-np.tanh(5.*distance))/8.
        diff=np.abs(expected-got)
        delta=np.diff(distance)
        change=np.diff(got)
        closer=delta<-.001
        farther=delta>.001
        rows.append(dict(seed=s['seed'],lane=i,controls=len(got),max_error=float(diff.max()),
            closer_steps=int(closer.sum()),closer_reward_increased=int((closer&(change>0)).sum()),
            farther_steps=int(farther.sum()),farther_reward_decreased=int((farther&(change<0)).sum()),
            reward_min=float(got.min()),reward_max=float(got.max()),t=t+1))
assert len(rows)==8
print(json.dumps(dict(episodes=len(rows),rows=rows,worst_formula_error=max(r['max_error'] for r in rows),
    totals={k:sum(r[k] for r in rows) for k in ('controls','closer_steps','closer_reward_increased','farther_steps','farther_reward_decreased')})))
"""
proc=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],
    capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),timeout=45)
if proc.returncode:
    raise RuntimeError(proc.stderr[-1500:])
print(proc.stdout.strip())
