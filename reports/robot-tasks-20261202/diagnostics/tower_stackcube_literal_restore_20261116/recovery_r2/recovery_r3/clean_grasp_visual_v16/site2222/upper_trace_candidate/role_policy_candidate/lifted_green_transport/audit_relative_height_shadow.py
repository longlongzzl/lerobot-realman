"""Re-score saved transitions with a support-relative height cost, without modifying any environment."""
import os
import subprocess

worker = """
import hashlib
import json
from pathlib import Path
import numpy as np

base=Path('/data4/py')
root=lambda n:base/n/'artifacts'
read=lambda p:json.loads(p.read_bytes())

def archive(folder,scene,key,suffix):
    path=folder/scene[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene[suffix]
    with np.load(path,allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))

def uplift_cost(eligible,bottom,red_z,up):
    face=red_z+.020*up
    assert np.all(face[eligible]>.04)
    # Additional raw cost only between the existing low threshold and the red top.
    fraction=np.clip((face-bottom)/np.maximum(face-.04,1.e-6),0,1)
    return np.where(eligible&(bottom>.04),fraction,0.)

def reference(it):
    folder=root('eval_tower_green_postlift_%04d_fixed_2222_20261126'%it)
    receipt=read(folder/'EVALUATION_RECEIPT.json')
    assert receipt['passed'] and receipt['episodes']==256 and receipt['optimizer_steps']==receipt['training_steps']==0
    return folder,read(folder/'REPORT.json')

def times(scene,lane):
    return [scene['first_ticks'][key][lane] for key in (
        'red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]

def native(it):
    folder,rep=reference(it)
    out=dict(qualified=0,lower_inward=0,paid_more=0,shadow_paid_more=0,first_grip_losses=0,
        current_immediately_pays_drop=0,shadow_immediately_pays_drop=0,newly_immediately_pays_drop=0)
    for sc in rep['scenes']:
        upper=archive(folder,sc,'upper_trace','upper_trace_sha')
        ledger=archive(folder,sc,'contact_ledger','contact_ledger_sha')
        for i,end in enumerate(sc['original_episode_end_steps']):
            f=times(sc,i)
            if not all(f) or sorted(f)!=f:
                continue
            out['qualified']+=1
            L=f[-1]
            h={k:v[:end,i] for k,v in upper.items()}
            p={k:v[:end,i] for k,v in ledger.items()}
            held=(h['active']>.5)&(h['grip']>.5)&(h['supported']>.5)
            after=np.arange(1,end+1)>L
            eligible=after&held&(h['top_pose']<.5)
            far=h['xy']>=.020
            expected=3+2*(1-np.tanh(5*np.hypot(h['xy'],h['z']-.03*far)))-(h['clearance']<=.04)
            assert np.allclose(expected[eligible],p['upper_reward'][eligible],rtol=0,atol=2e-5)
            cost=uplift_cost(eligible,h['clearance'],p['red_z'],p['red_up_z'])
            low=eligible&far&(h['z']<0)&(h['clearance']>.04)
            overlap=low[:-1]&low[1:]&(np.diff(h['xy'])<-.0001)&(np.diff(h['z'])<-.0001)
            out['lower_inward']+=int(overlap.sum())
            out['paid_more']+=int(np.count_nonzero(overlap&(np.diff(p['upper_reward'])>1e-5)))
            out['shadow_paid_more']+=int(np.count_nonzero(overlap&(np.diff(p['upper_reward']-cost)>1e-5)))
            breaks=np.flatnonzero(~held[L-1:])
            if len(breaks):
                j=L-1+int(breaks[0])
                if h['supported'][j]>.5 and h['grip'][j]<.5 and h['table_contact'][j]<.5:
                    out['first_grip_losses']+=1
                    now=float(p['paid'][j]-p['paid'][j-1])
                    proposed=now-float(cost[j]-cost[j-1])/8
                    out['current_immediately_pays_drop']+=int(now>=0)
                    out['shadow_immediately_pays_drop']+=int(proposed>=0)
                    out['newly_immediately_pays_drop']+=int(proposed>=0 and now<0)
    return out

fixed,ref=reference(1394)
height=root('eval_tower_height_contact_1394_2222_20261127')
receipt=read(height/'EVALUATION_RECEIPT.json')
assert receipt['passed'] and receipt['episodes']==512 and receipt['training_steps']==receipt['optimizer_steps']==0
rep=read(height/'REPORT.json')
assert rep['model']==ref['model']
matched=[]
for sc in ref['scenes']:
    groups=[next(v for v in rep['scenes'] if v['seed']==sc['seed'] and v['assist']==mode) for mode in (False,True)]
    a,b=[archive(height,g,'trace','sha') for g in groups]
    for i,end in enumerate(sc['original_episode_end_steps']):
        f=times(sc,i)
        if not all(f) or sorted(f)!=f:continue
        L=f[-1]
        assert groups[0]['first'][i][3]==groups[1]['first'][i][3]==L
        assert np.array_equal(a['green_x'][:L,i],b['green_x'][:L,i])
        runs=[]
        for sig in (a,b):
            h={k:v[:,i] for k,v in sig.items()}
            eligible=(np.arange(1,301)>L)&(h['active']>.5)&(h['green_grip']>.5)&(h['supported']>.5)&(h['top_pose']<.5)
            cost=uplift_cost(eligible,h['green_bottom'],h['red_z'],h['red_up_z'])
            runs.append((h['reward'],h['reward']-cost/8,h['active']))
        for n in (4,8,16,32):
            if L+n>end or not all(np.all(g[2][L:L+n]>.5) for g in runs):continue
            weights=.95**np.arange(n)
            before=float(weights@(runs[1][0][L:L+n]-runs[0][0][L:L+n]))
            after=float(weights@(runs[1][1][L:L+n]-runs[0][1][L:L+n]))
            matched.append(dict(n=n,seed=sc['seed'],lane=i,actual=before,shadow=after))
paired={}
for n in (4,8,16,32):
    rows=[r for r in matched if r['n']==n]
    paired[n]=dict(n=len(rows),actual_favors_height=sum(r['actual']>1e-5 for r in rows),
        shadow_favors_height=sum(r['shadow']>1e-5 for r in rows),
        med_original=float(np.median([r['actual'] for r in rows])),med_shadow=float(np.median([r['shadow'] for r in rows])),
        same_start_gain=float(np.median([r['shadow']-r['actual'] for r in rows])))
print(json.dumps(dict(native={it:native(it) for it in (1230,1394,1640,2050,2441)},matched_height=paired,
    formula='replace 1[bottom<=.04] by clip((red_top-bottom)/(red_top-.04),0,1) only during qualified, held, supported transport outside accepted pose; red_top=red_z+.020*up_z', rows=matched)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker],
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
    capture_output=True,text=True,timeout=100)
if p.returncode:raise RuntimeError(p.stderr[-1400:])
print(p.stdout.strip())
