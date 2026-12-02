"""Offline reward comparison on matched physical trajectories; default training reward stays in the saved run."""
import json
import os
from pathlib import Path
import subprocess

code="""
from pathlib import Path
import hashlib,json
import numpy as np
root=Path('/data4/py')
guided=root/'diag_tower_natural_green_release_1640_2222_20261126/artifacts'
original=root/'diag_tower_vertical_carry_1640_2222_20261126_r2/artifacts'
rep=[json.loads((x/'REPORT.json').read_bytes()) for x in (guided,original)]
assert rep[0]['model']==rep[1]['model']
reports=[{(s['seed'],s['assist']):s for s in r['scenes']} for r in rep]
def get(folder,sc):
    f=folder/sc['trace'];assert hashlib.sha256(f.read_bytes()).hexdigest()==sc['sha']
    with np.load(f,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
def phi(h,i):
    horizontal=h['xy'][:,i].astype('d')
    hover=.03*np.clip(horizontal/.02,0,1)
    distance=np.hypot(horizontal,h['z'][:,i].astype('d')-hover)
    return 2*(1-np.tanh(5*distance))
def window(a,b,i,j,phi_origin):
    out={}
    gamma=.95
    p=[phi(z,i)-phi_origin for z in (a,b)]
    assert abs(p[0][j-1]-p[1][j-1])<5e-5
    for n in (4,8,16,32,64):
        if j+n>300 or not all((h['active'][j:j+n,i]>.5).all() for h in (a,b)):continue
        rr=[h['reward'][j:j+n,i].astype('d') for h in (a,b)]
        w=gamma**np.arange(n)
        stock=float(w@(rr[1]-rr[0]))
        cand=[r+gamma*u[j:j+n]-u[j-1:j+n-1] for r,u in zip(rr,p)]
        shaped=float(w@(cand[1]-cand[0]))
        assert abs((shaped-stock) - (gamma**n*(p[1][j+n-1]-p[0][j+n-1])-(p[1][j-1]-p[0][j-1])))<1e-8
        out[n]=dict(current=stock,with_potential=shaped)
    return out
cases=[]
for seed in range(30001,30009):
    a,b=reports[0][seed,False],reports[0][seed,True]
    s=reports[1][seed,False]
    g0,g1,orig=get(guided,a),get(guided,b),get(original,s)
    for key,x in a['records'].items():
        i=int(key);j=x['t']-1;y=b['records'].get(key)
        if not y or x['t']!=y['t'] or x['rgb']!=y['rgb'] or a['initial_rgb'][i]!=s['initial_rgb'][i]:continue
        basic=('active','supported','green_grip','green_bottom','xy','z','reward','jaw')
        if not all(np.allclose(orig[k][:j,i],g0[k][:j,i],atol=3e-5,rtol=1e-5) for k in basic):continue
        origin=phi(orig,i)[j-1]
        one=dict(seed=seed,lane=i,transport=window(orig,g0,i,j,origin))
        u,v=a['release_observations'].get(key),b['release_observations'].get(key)
        if u and v and u['t']==v['t'] and u['rgb']==v['rgb']:
            one['release']=window(g0,g1,i,u['t']-1,origin)
        cases.append(one)
def summary(rows):
    ret={}
    for key in ('transport','release'):
        ret[key]={}
        for n in (4,8,16,32,64):
            v=[r[key][n] for r in rows if n in r.get(key,{})]
            if not v:continue
            ret[key][n]=dict(n=len(v),current_positive=sum(r['current']>0 for r in v),shaped_positive=sum(r['with_potential']>0 for r in v),
                current_median=float(np.median([r['current'] for r in v])),shaped_median=float(np.median([r['with_potential'] for r in v])))
    return ret
print(json.dumps(dict(model=rep[0]['model'],matched=len(cases),all=summary(cases),
    earlier_seeds=summary([r for r in cases if r['seed']<=30004]),later_seeds=summary([r for r in cases if r['seed']>30004]),rows=cases)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=80)
if p.returncode:
    raise RuntimeError(p.stderr[-1500:])
print(p.stdout.strip())
