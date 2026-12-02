import json
import os
from pathlib import Path
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_release_role_policy_1640_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    job=next((r for r in map(json.loads,stream) if r['id']==work.name),{})
out=dict(status=job.get('status'),rc=job.get('exit_code'),gpu=job.get('gpu'))
if (art/'REPORT.json').is_file():
    out['groups']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code=r"""
import hashlib,json,sys
from pathlib import Path
import numpy as np

art=Path(sys.argv[1])
read=lambda p:json.loads(p.read_bytes())
old=art.parents[1]/'diag_tower_own_home_roles_1640_2222_20261126/artifacts'
ref=read(old/'REPORT.json');rep=read(art/'REPORT.json')
assert rep['model']==ref['model']==rep['donor_model'] and rep['train_steps']==rep['optimizer_updates']==0
assert (art/'SIM_RESULT_VERIFIED.json').is_file() and (art/'TEARDOWN_READY.json').is_file()
modes=['new_upper','release_roles'];seeds=[839117,593471,713923,427661]
groups={(s['seed'],s['mode']):s for s in rep['scenes']}
oldraw={s['seed']:s for s in ref['scenes'] if s['mode']=='new_upper'}
def load(s,name,key):
    p=art/s[name];assert hashlib.sha256(p.read_bytes()).hexdigest()==s[key]
    with np.load(p,allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
def first(mask,n):
    inds=np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,dtype=int),'valid')==n)
    return int(inds[0]+n) if len(inds) else 0
records={m:[] for m in modes}
prefixes=home_equal=repeat=0
differences=[]
for seed in seeds:
    s0,s1=(groups[seed,m] for m in modes)
    reference=oldraw[seed]
    assert s0['initial']==s1['initial']==reference['initial'] and max(s['max_home_error'] for s in (s0,s1))<.01
    assert all(np.allclose(s['initial_pose'],reference['initial_pose'],atol=1e-5,rtol=0) for s in (s0,s1))
    assert s0['rows']==reference['rows']
    repeat+=32;home_equal+=32
    gs=[load(s,'geometry','geometry_sha') for s in (s0,s1)]
    ps=[load(s,'role_trace','role_sha') for s in (s0,s1)]
    for i in range(32):
        t=np.flatnonzero(ps[1]['select_roles'][:,i]>.5)
        k=int(t[0]) if len(t) else 300
        assert np.array_equal(ps[1]['select_roles'][:,i],ps[1]['recorded_ready'][:,i]) and not ps[0]['select_roles'][:,i].any()
        deltas={key:float(np.max(np.abs(gs[0][key][:k,i]-gs[1][key][:k,i]),initial=0))
                for key in gs[0] if not np.allclose(gs[0][key][:k,i],gs[1][key][:k,i],atol=2e-5,rtol=1e-5)}
        prefixes+=not bool(deltas)
        if deltas:differences.append(dict(seed=seed,lane=i,controls=k,fields=deltas))
        for j,scene in enumerate((s0,s1)):
            r=scene['rows'][i];h={n:v[:,i] for n,v in gs[j].items()};p={n:v[:,i] for n,v in ps[j].items()}
            live=h['active']>.5
            phase=p['phase_orig']>.5
            ready=np.maximum.accumulate(np.convolve(phase.astype(int),np.ones(10,dtype=int),'full')[:len(phase)]>=10)
            assert np.array_equal(ready[live],p['recorded_ready'][live]>.5)

            low=live&(h['supported']>.5)
            bottom=first(low,10)
            red=live&(h['red_clean']>.5)&(h['red_bottom']>.04)
            red_lift=first(red,10)
            timed=low&(h['after']>.5)
            grip=timed&(h['clean_green']>.5)
            lift=grip&(h['green_bottom']>.04)
            gt=first(grip,3);lt=first(lift,10);ft=first(timed&(h['good']>.5)&(h['top_load']>.5),20)
            assert [bottom,gt,lt,ft]==[r['first'][k] for k in ('base','grip3','lift10','full20')]
            tt=first(live&(p['select_roles']>.5),1)
            gmin=float(h['target_xy'][grip].min()*1000) if np.any(grip) else None
            records[modes[j]].append(dict(seed=seed,lane=i,lower=bottom,red_lift=red_lift,
                kept=bool(bottom and r['end_base']),grip=gt,lift=lt,near=r['first']['near25'],
                ordered_lift=bool(0<red_lift<bottom<gt<=lt),top=r['first']['top'],full20=ft,success=r['success'],
                ordered_full=bool(r['success'] and 0<red_lift<bottom<gt<=lt<ft),selected=tt,target_mm=gmin,
                selected_then_no_lower=bool(tt and not bottom),end=r['end']))
def summary(rr):
    keys=('red_lift','lower','kept','near','grip','lift','ordered_lift','top','full20','success','ordered_full','selected','selected_then_no_lower')
    return {k:sum(bool(r[k]) for r in rr) for k in keys}
print(json.dumps(dict(model=rep['model'],identical_home=home_equal,matched_through_first_input_change=prefixes,repeated_native=repeat,
    prefix_differences=differences,totals={m:summary(rr) for m,rr in records.items()},per_seed={m:{s:summary([r for r in rr if r['seed']==s]) for s in seeds} for m,rr in records.items()},
    candidate_grips=[r for r in records['release_roles'] if r['grip'] or r['success']])))
"""
if out['status']=='completed':
    p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1500:])
    out.update(json.loads(p.stdout))
if out['status']=='failed':
    with (art/'native.log').open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-2400));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out,allow_nan=False))
