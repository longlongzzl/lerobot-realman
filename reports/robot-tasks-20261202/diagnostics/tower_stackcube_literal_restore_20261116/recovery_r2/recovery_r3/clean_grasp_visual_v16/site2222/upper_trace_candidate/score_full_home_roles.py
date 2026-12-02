"""Audit the same frozen Tower actor running both physical placements from HOME."""
import json
from pathlib import Path
import os
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_own_home_roles_1640_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next((r for r in map(json.loads,stream) if r['id']==work.name),{})
out=dict(status=row.get('status'),rc=row.get('exit_code'),gpu=row.get('gpu'))
if (art/'REPORT.json').is_file():
    out['groups']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
analysis=r"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
art=Path(sys.argv[1])
read=lambda p:json.loads(p.read_bytes())
recipe=read(art.parent/'recipe.json')
rep=read(art/'REPORT.json')
assert rep['model']==rep['donor_model']==recipe['model_digest']
assert rep['train_steps']==rep['optimizer_updates']==0 and (art/'TEARDOWN_READY.json').is_file() and (art/'SIM_RESULT_VERIFIED.json').is_file()
seeds=[839117,593471,713923,427661]
modes=['new_upper','roles_lower_phase']
assert recipe['seeds']==seeds and recipe['modes']==modes
groups={(s['seed'],s['mode']):s for s in rep['scenes']}
assert len(groups)==8
def load(s,key,digest_key):
    f=art/s[key]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==s[digest_key]
    with np.load(f,allow_pickle=False) as z:
        vals=z['values'].astype(float); keys=z['fields'].tolist()
    assert vals.shape==(300,32,len(keys)) and np.isfinite(vals).all()
    return {key:vals[:,:,j] for j,key in enumerate(keys)}
stats={mode:[] for mode in modes}
same=untransformed=0
for seed in seeds:
    x,y=(groups[seed,m] for m in modes)
    assert x['initial']==y['initial'] and np.allclose(x['initial_pose'],y['initial_pose'],rtol=0,atol=1e-5)
    assert max(x['max_home_error'],y['max_home_error'])<.01
    g=[load(s,'geometry','geometry_sha') for s in [x,y]]
    inputs=[load(s,'role_trace','role_sha') for s in [x,y]]
    for i,(r0,r1) in enumerate(zip(x['rows'],y['rows'])):
        a,b=r0['handoff'],r1['handoff']
        assert (a is None)==(b is None)
        if a:
            assert a['rgb']==b['rgb'] and a['t']==b['t'] and np.allclose(a['physical'],b['physical'],rtol=1e-5,atol=2e-5)
        k=300 if a is None else a['t']-1
        for field in g[0]:
            assert np.allclose(g[0][field][:k,i],g[1][field][:k,i],atol=2e-5,rtol=1e-5),(seed,i,field)
        same+=1
        if a is None:
            assert r0==r1
            untransformed+=1
        for idx,(scene,r) in enumerate(zip([x,y],[r0,r1])):
            h={n:v[:,i] for n,v in g[idx].items()}
            p={n:v[:,i] for n,v in inputs[idx].items()}
            valid=(h['active']>.5)&(h['after']>.5)
            support=valid&(h['supported']>.5)
            held=support&(h['clean_green']>.5)
            high=held&(h['green_bottom']>.04)
            assert np.array_equal(valid,p['after']>.5)
            if idx==1:
                assert not p['phase_used'][valid].any() and not p['green_px'][~valid].any()
            else:
                assert np.array_equal(p['phase_orig'],p['phase_used']) and not p['green_px'].any()
            def streak(flags,n):
                return bool(np.any(np.convolve(flags.astype(int),np.ones(n,dtype=int),'valid')==n))
            flags=r['first']
            assert bool(flags['grip3'])==streak(held,3) and bool(flags['lift10'])==streak(high,10)
            relevant=bool(a)
            if flags['lift10']:
                assert flags['lift10']>flags['base']>0
            rec=dict(seed=seed,lane=i,lower=relevant,base_end=r['end_base'],grip3=bool(flags['grip3']),
                lift10=bool(flags['lift10']),near25=bool(flags['near25']),full=bool(r['success']),top=bool(flags['top']),
                top_released=streak(support&(h['top_load']>.5)&(h['top_pose']>.5)&(~held)&(h['finger_red']<.5),10),
                full20=bool(flags['full20']),within20_held=bool((held&(h['target_xy']<.02)).any()),
                best_xy_while_held_mm=round(1000*float(h['target_xy'][held].min()),2) if held.any() else None,
                both_fingers_base=bool(((h['finger_red']>.5)|(h['finger_blue']>.5))[valid].any()),
                first=flags,episode_end=r['end'],end_base_after=bool(a and r['end_base']))
            stats[modes[idx]].append(rec)
def summarize(rows):
    return {k:sum(r[k] for r in rows) for k in ('lower','end_base_after','grip3','lift10','near25','within20_held','top','top_released','full20','full')}
print(json.dumps(dict(model=rep['model'],seeds=seeds,matched_prefixes=same,unmodified_layouts=untransformed,
    modes={m:summarize(rr) for m,rr in stats.items()},by_seed={m:{s:summarize([r for r in rr if r['seed']==s]) for s in seeds} for m,rr in stats.items()},
    upper_cases=[r for r in stats['roles_lower_phase'] if r['grip3'] or r['full']],
    clips=[dict(seed=s['seed'],lane=s['lane'],file=s['clip'],sha=s['clip_sha']) for s in rep['scenes'] if s['mode']=='roles_lower_phase'])))
"""
if out['status']=='completed':
    p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',analysis,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1500:])
    out.update(json.loads(p.stdout))
if out['status']=='failed':
    with (art/'native.log').open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-2000));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out,allow_nan=False))
