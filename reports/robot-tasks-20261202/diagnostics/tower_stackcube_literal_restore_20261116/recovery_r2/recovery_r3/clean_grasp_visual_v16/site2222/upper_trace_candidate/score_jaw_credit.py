"""Score exact pre-close prefixes, physical jaw travel, contacts, and green lift after a jaw-only intervention."""
import json
import os
import subprocess
from pathlib import Path

base=Path('/data4/py')
work=base/'diag_tower_stage_green_jaw_only_1640_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next((r for l in stream if (r:=json.loads(l))['id']==work.name),{})
out=dict(status=row.get('status'),gpu=row.get('gpu'),rc=row.get('exit_code'),finished=(art/'TEARDOWN_READY.json').is_file())
if (art/'REPORT.json').is_file():
    out['scenes']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code=r"""
import hashlib,json,sys
from pathlib import Path
import numpy as np

art=Path(sys.argv[1])
old=art.parents[1]/'diag_tower_stage_sampled_credit_1640_2222_20261126/artifacts'
read=lambda p:json.loads(p.read_bytes())
a,b=read(old/'REPORT.json'),read(art/'REPORT.json')
assert a['model']==b['model'] and a['donor_model']==b['donor_model'] and b['train_steps']==b['optimizer_updates']==0
prior={(s['seed'],s['mode']):s for s in a['scenes']}
def load(folder,s,key,check):
    path=folder/s[key]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==s[check]
    with np.load(path,allow_pickle=False) as z:
        return z['values'].astype(float),z['fields'].tolist()
def value_trace(folder,scene):
    with np.load(folder/scene['trace'],allow_pickle=False) as data:
        return data['final_value'].astype(float)

def credit(row,final,i,t,stop):
    assert row['active'][t:stop].all() and stop==300
    support=row['supported']>.5
    gamma=np.full(stop,.95)
    carry=np.full(stop,.95*.95)
    run=0
    qualified=False
    for k,flag in enumerate(support):
        run=run+1 if flag else 0
        qualified|=run>=10
        if qualified and flag:
            gamma[k]=carry[k]=.99
    value=np.r_[row['value'],final[i]]
    res=row['reward']+gamma*value[1:]-value[:-1]
    def estimate(n):
        return float(np.r_[1.,np.cumprod(carry[t:t+n-1])] @ res[t:t+n])
    horizons=[min(stop-t,96-(phase+t)%96) for phase in range(0,96,12)]
    return np.array([estimate(n) for n in horizons]),estimate(stop-t),horizons

def longest(mask):
    best=run=0
    for flag in mask:
        run=run+1 if flag else 0
        best=max(best,run)
    return best
same_home=others=unchanged=0;starts=set();rows=[]
for s in b['scenes']:
    ref=prior[s['seed'],s['mode']]
    h,names=load(art,s,'trace','trace_sha')
    original,fields=load(old,ref,'trace','trace_sha')
    extra,en=load(art,s,'jaw_trace','jaw_sha')
    assert names==fields and h.shape==original.shape and len(h)==len(extra)==300
    for i,(ra,rb) in enumerate(zip(ref['rows'],s['rows'])):
        matched=(ref['initial'][i]==s['initial'][i] and np.allclose(ref['initial_pose'][i],s['initial_pose'][i],atol=1e-5,rtol=0))
        same_home+=matched
        e={k:extra[:,i,j] for j,k in enumerate(en)}
        n={k:h[:,i,j] for j,k in enumerate(names)}
        o={k:original[:,i,j] for j,k in enumerate(fields)}
        plan=s['planned'].get(str(i))
        if plan is None:
            others+=1
            assert not e['pulse'].any()
            unchanged+=ra==rb
            continue
        assert matched and ra['handoff']==rb['handoff']
        t=plan['control']-1
        end=t+14
        assert np.allclose(h[:t,i],original[:t,i],atol=2e-4,rtol=1e-5)
        assert np.flatnonzero(e['pulse']>.5).tolist()==list(range(t,end))
        assert (n['jaw'][t:end]==1).all() and abs(e['unmodified_jaw'][t]-o['jaw'][t])<2e-4
        valid=(n['active']>.5)&(n['supported']>.5)
        clean=valid&(e['raw_green']>.5)&(e['table']<.5)
        raw=(e['raw_green']>.5)&(n['active']>.5)
        lift=clean&(e['green_bottom']>.04)
        links={k:round(float(e[k][t:end].max()),3) for k in en[9:] if e[k][t:end].max()>.01}
        starts.add((s['seed'],i))
        assert abs(n['value'][t]-o['value'][t])<2e-4 and rb['end']==ra['end']==300
        old96,old300,horizons=credit(o,value_trace(old,ref),i,t,ra['end'])
        new96,new300,_=credit(n,value_trace(art,s),i,t,rb['end'])
        native_jaw=e['unmodified_jaw'][t:end]
        success_ticks=np.flatnonzero(clean[t:end])
        first_clean=int(success_ticks[0]+1) if len(success_ticks) else None
        rows.append(dict(seed=s['seed'],lane=i,mode=s['mode'],control=t+1,initial_mm=round(plan['distance_m']*1000,3),
            offset_xyz_mm=[round(1000*e[k][t-1],2) for k in ('dx','dy','dz')],native_jaw=round(float(o['jaw'][t]),4),
            initial_jaw_rad=round(float(e['actual_jaw_rad'][t-1]),4),max_jaw_rad=round(float(e['actual_jaw_rad'][t:end].max()),4),
            contact_forces_N=links,table_ticks=int(e['table'][t:end].sum()),raw_grip_run=longest(raw[t:end]),
            clean_grip_run=longest(clean[t:]),clean_grip_during_pulse=longest(clean[t:end]),lift_run=longest(lift[t:]),
            max_green_bottom_mm=round(1000*float(e['green_bottom'][t:end].max()),2),base_end=rb['end_base'],full=rb['success'],
            first_clean_offset=first_clean,native_jaw_if_free=np.round(native_jaw,3).tolist(),
            actual_closed_jaw_rad=np.round(e['actual_jaw_rad'][t:end],3).tolist(),
            replay_horizons=horizons,native_adv_delta=np.round(new96-old96,4).tolist(),
            whole_episode_adv_delta=round(new300-old300,4),immediate_reward_delta=round(float(.99**np.arange(14)@(n['reward'][t:end]-o['reward'][t:end])),4)))
print(json.dumps(dict(model=b['model'],same_home=same_home,unmodified_lanes=others,
    identical_unmodified_outcomes=unchanged,matched_layouts=len(starts),tested=len(rows),cases=rows)))
"""
if out['finished'] and out['status']=='completed':
    p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1700:])
    out.update(json.loads(p.stdout))
log=art/'native.log'
if log.is_file():
    with log.open('rb') as stream:
        stream.seek(0,2)
        stream.seek(max(0,stream.tell()-700))
        out['log']=stream.read().decode(errors='replace')
print(json.dumps(out))
