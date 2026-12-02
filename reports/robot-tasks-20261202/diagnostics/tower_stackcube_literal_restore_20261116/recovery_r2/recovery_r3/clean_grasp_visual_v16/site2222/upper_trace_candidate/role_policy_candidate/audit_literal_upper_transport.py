"""Build an offline comparison of the existing, working red carry formula on upper carry only."""
from pathlib import Path
import os
import subprocess

here=Path('/data4/py')
code="""
from pathlib import Path
import hashlib,json
import numpy as np
base=Path('/data4/py')
dirs=[base/(n+'/artifacts') for n in ['diag_tower_natural_green_release_1640_2222_20261126','diag_tower_vertical_carry_1640_2222_20261126_r2']]
rep=[json.loads((d/'REPORT.json').read_bytes()) for d in dirs]
groups=[{(s['seed'],s['assist']):s for s in r['scenes']} for r in rep]
assert rep[0]['model']==rep[1]['model']
def data(sc,folder):
    path=folder/sc['trace']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sc['sha']
    with np.load(path,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
def extra(h,i,L):
    xy=h['xy'][:,i].astype('d');z=h['z'][:,i].astype('d')
    gate=(np.arange(1,len(xy)+1)>L)&(h['active'][:,i]>.5)&(h['supported'][:,i]>.5)&(h['green_grip'][:,i]>.5)&(h['top_pose'][:,i]<.5)
    current=1.-np.tanh(5*np.hypot(xy,z))
    transfer=1.-np.tanh(5*np.hypot(xy,z-np.where(xy>=.020,.030,0)))
    # Reconstruct every affected paid control before substituting the lower pair's two original transport statements.
    expect=(8+4+current-(h['green_bottom'][:,i]<=.04).astype('d'))/8
    if gate.any():assert np.max(np.abs(h['reward'][gate,i]-expect[gate]))<1e-5
    return np.where(gate,(3.+2.*transfer-(4.+current))/8.,0.)
def score(a,b,ea,eb,i,j):
    ans={}
    for n in (4,8,16,32,64):
        sl=slice(j,j+n)
        if j+n>300 or not all((q['active'][sl,i]>.5).all() for q in [a,b]):continue
        w=.95**np.arange(n)
        raw=float(w@(b['reward'][sl,i]-a['reward'][sl,i]))
        ans[n]=dict(current=raw,transfer=raw+float(w@(eb[sl]-ea[sl])))
    return ans
rows=[]
for seed in range(30001,30009):
    a,b=groups[0][seed,False],groups[0][seed,True]
    stock=groups[1][seed,False]
    ga,gb,gs=data(a,dirs[0]),data(b,dirs[0]),data(stock,dirs[1])
    for key,x in a['records'].items():
        i=int(key);j=x['t']-1
        y=b['records'].get(key)
        if not y or x['rgb']!=y['rgb'] or x['t']!=y['t'] or not np.allclose(gs['xy'][:j,i],ga['xy'][:j,i],rtol=1e-5,atol=3e-5):continue
        lifts=[s['first'][i][3] for s in (a,b,stock)]
        assert len(set(lifts))==1 and lifts[0]>0
        ea,eb,es=[extra(g,i,lifts[0]) for g in [ga,gb,gs]]
        item=dict(seed=seed,lane=i,transport=score(gs,ga,es,ea,i,j))
        u,v=a['release_observations'].get(key),b['release_observations'].get(key)
        if u and v and u['t']==v['t'] and u['rgb']==v['rgb']:
            item['release']=score(ga,gb,ea,eb,i,u['t']-1)
        rows.append(item)
out={}
for role in ['transport','release']:
    out[role]={}
    for n in (4,8,16,32,64):
        a=[r[role][n] for r in rows if n in r.get(role,{})]
        if a:
            out[role][n]=dict(n=len(a),current_positive=sum(v['current']>0 for v in a),copy_positive=sum(v['transfer']>0 for v in a),
                              current_median=float(np.median([v['current'] for v in a])),copy_median=float(np.median([v['transfer'] for v in a])))
print(json.dumps(dict(model=rep[0]['model'],matched=len(rows),summary=out,rows=rows)))
"""
proc=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=80)
if proc.returncode:raise RuntimeError(proc.stderr[-1400:])
print(proc.stdout.strip())
