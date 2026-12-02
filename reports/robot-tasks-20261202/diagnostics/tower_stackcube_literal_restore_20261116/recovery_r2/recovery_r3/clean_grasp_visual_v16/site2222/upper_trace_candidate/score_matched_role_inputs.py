"""Read-only matched physical comparison for the visual-role and phase-input factorial."""
import json
import os
from pathlib import Path
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_stage_matched_role_inputs_1640_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next((r for r in map(json.loads,stream) if r['id']==work.name),{})
out=dict(status=row.get('status'),code=row.get('exit_code'),gpu=row.get('gpu'))
if (art/'REPORT.json').is_file():
    out['groups']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code=r"""
import hashlib,json,sys
from pathlib import Path
import numpy as np

art=Path(sys.argv[1])
old=art.parents[1]/'diag_tower_stage_sampled_credit_1640_2222_20261126/artifacts'
read=lambda p:json.loads(p.read_bytes())
original=read(old/'REPORT.json')
result=read(art/'REPORT.json')
assert (art/'SIM_RESULT_VERIFIED.json').is_file() and (art/'TEARDOWN_READY.json').is_file()
assert original['model']==result['model'] and original['donor_model']==result['donor_model']
assert result['train_steps']==result['optimizer_updates']==0
orig={s['seed']:s for s in original['scenes'] if s['mode']=='new_upper'}
groups={(s['seed'],s['mode']):s for s in result['scenes']}
summaries={}
for mode in ['new_upper','lower_phase','roles','roles_lower_phase']:
    rows=[];paired_home=0;identical_baseline=0
    for seed,reference in orig.items():
        scene=groups[seed,mode]
        assert scene['initial']==reference['initial'] and np.allclose(scene['initial_pose'],reference['initial_pose'],rtol=0,atol=1e-5)
        paired_home+=len(scene['initial'])
        trace=art/scene['role_trace']
        assert hashlib.sha256(trace.read_bytes()).hexdigest()==scene['role_sha']
        with np.load(trace,allow_pickle=False) as z:
            h=z['values'].astype(float);fields=z['fields'].tolist()
        for i,(r0,r) in enumerate(zip(reference['rows'],scene['rows'])):
            if mode=='new_upper':
                assert r0==r
                identical_baseline+=1
            a,b=r0['handoff'],r['handoff']
            assert (a is None)==(b is None)
            if a is None:continue
            assert a['t']==b['t'] and a['rgb']==b['rgb'] and np.allclose(a['physical'],b['physical'],rtol=1e-5,atol=2e-5)
            x={k:h[:,i,j] for j,k in enumerate(fields)}
            valid=x['after']>.5
            assert valid.any() and np.flatnonzero(valid)[0]+1==b['t']
            if mode in ('lower_phase','roles_lower_phase'): assert not x['phase_used'][valid].any()
            else: assert np.array_equal(x['phase_orig'],x['phase_used'])
            if mode in ('new_upper','lower_phase'): assert not x['green_px'].any()
            if mode=='new_upper':assert (x['arm_delta']==0).all() and np.array_equal(x['jaw_before'],x['jaw_after'])
            difference=None if r['min_mm'] is None or r0['min_mm'] is None else r0['min_mm']-r['min_mm']
            rows.append(dict(seed=seed,lane=i,first=r['first'],base_end=r['end_base'],success=r['success'],min_mm=r['min_mm'],gain=difference,
                green_pixels_seen=bool((x['green_px'][valid]>0).any()),first_arm_delta=float(x['arm_delta'][valid][0]),
                first_jaw_delta=float((x['jaw_after']-x['jaw_before'])[valid][0]),base_change=int(r['end_base'])-int(r0['end_base'])))
    assert len(rows)==37 and paired_home==64
    dist=[r['min_mm'] for r in rows if r['min_mm'] is not None]
    summary=dict(home=paired_home,matched=len(rows),identical_baseline=identical_baseline,
        events={k:sum(bool(r['first'][k]) for r in rows) for k in ('near25','contact','grip3','lift10','top','full20')},
        base_end=sum(r['base_end'] for r in rows),success=sum(r['success'] for r in rows),
        base_acquired=sum(r['base_change']==1 for r in rows),base_lost=sum(r['base_change']==-1 for r in rows),
        closer20=sum(r['gain'] is not None and r['gain']>=20 for r in rows),farther20=sum(r['gain'] is not None and r['gain']<=-20 for r in rows),
        median_closest_mm=float(np.median(dist)),green_pixels_seen=sum(r['green_pixels_seen'] for r in rows),
        median_first_arm_change=float(np.median([r['first_arm_delta'] for r in rows])),
        median_first_jaw_change=float(np.median([r['first_jaw_delta'] for r in rows])),
        grips=[r for r in rows if r['first']['grip3']])
    summaries[mode]=summary
print(json.dumps(dict(model=result['model'],modes=summaries),allow_nan=False))
"""
if out['status']=='completed':
    p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1600:])
    out.update(json.loads(p.stdout))
log=art/'native.log'
if log.is_file() and out['status']=='failed':
    with log.open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-1800));out['log']=stream.read().decode(errors='replace')
print(json.dumps(out,allow_nan=False))
