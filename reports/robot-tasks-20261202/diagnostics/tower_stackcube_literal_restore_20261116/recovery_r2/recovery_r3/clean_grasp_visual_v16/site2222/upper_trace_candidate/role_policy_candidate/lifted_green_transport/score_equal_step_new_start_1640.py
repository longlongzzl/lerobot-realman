"""Score equal-budget suffixes only where both policies were handed the same actual grip."""
from pathlib import Path
import hashlib,os,json,subprocess

iteration=1640
base=Path('/data4/py')
job='eval_tower_equal_step_new_start_%04d_2222_20261127'%iteration
art=base/job/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==job),{})
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),rc=row.get('exit_code'))
if (art/'REPORT.json').exists():out['scenes']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np
art=Path(sys.argv[1])
rep=json.loads((art/'REPORT.json').read_bytes())
assert len(rep['scenes'])==16 and rep['training_steps']==rep['optimizer_steps']==0
def read(s):
    p=art/s['trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha']
    with np.load(p,allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0))),z['issued'].copy()
def score(sc,h,i,j):
    t=np.arange(len(h['active']))
    active=(h['active'][:,i]>.5)&(t>=j)
    lower=h['lower'][:,i]>.5
    held=(h['held'][:,i]>.5)&lower&active
    assert held[j]
    pose=h['top_pose'][:,i]>.5
    load=h['top_load'][:,i]>.5
    xy=h['xy'][:,i]*1000;z=h['z'][:,i]*1000
    until=j+1
    while until<len(held) and held[until]:until+=1
    after={}
    for k in (4,8,16,32):
        x=j+k
        if x<until:after[k]=dict(xy_change_mm=float(xy[x]-xy[j]),z_change_mm=float(z[x]-z[j]))
    reason='end' if until==len(held) or not active[until] else ('lower_support' if not lower[until] else 'green_grip')
    return dict(first_break=reason,jaw_at_switch=float(h['jaw'][j+1,i]) if j+1<len(held) else None,
        previous_jaw=float(h['jaw'][j,i]),first_hold=until-j,all_held_steps=int(held.sum()),best_xy_mm=float(xy[held].min()),
        max_far_z_mm=float(z[held&(xy>=20)].max()) if np.any(held&(xy>=20)) else None,
        xy20=bool(np.any(held&(xy<=20))),xy10=bool(np.any(held&(xy<=10))),
        held_pose=bool(np.any(held&pose)),placed=bool(np.any(active&lower&pose&load&(h['jaw_clear'][:,i]>.5))),
        actual_full=bool(sc['first'][i][5]>0 and np.any(active&(h['success'][:,i]>.5))),early=after)

old_fixed=Path('/data4/py/eval_tower_green_postlift_1640_fixed_2222_20261126/artifacts')
original=json.loads((old_fixed/'REPORT.json').read_bytes())
assert original['model']==rep['models']['new']['model']==rep['models']['donor']['model']
old_matches=[]

pairs=[];miss=0;proposed=0
numerators={'old':0,'new':0}
for seed in sorted(set(x['seed'] for x in rep['scenes'])):
    a,b=[next(x for x in rep['scenes'] if x['seed']==seed and x['label']==k) for k in ('old','new')]
    da,aa=read(a);db,ab=read(b)

    original_seed=next(s for s in original['scenes'] if s['seed']==seed)
    assert b['initial_rgb']==original_seed['first_rgb_sha256']
    p=old_fixed/original_seed['upper_trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==original_seed['upper_trace_sha']
    with np.load(p,allow_pickle=False) as z:
        expected=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    equal=[]
    for i,n in enumerate(original_seed['original_episode_end_steps']):
        same=all(np.allclose(db[k][:n,i],expected[other][:n,i],rtol=1e-5,atol=3e-5) for k,other in
                 [('lower','supported'),('held','grip'),('xy','xy'),('z','z'),('top_pose','top_pose'),('top_load','top_load')])
        equal.append(bool(same))
    old_matches.extend(equal)

    for s,h in [(a,da),(b,db)]:
        ordered=np.array(s['first'])[:,5]>0
        observed=((h['active']>.5)&(h['success']>.5)).any(axis=0)
        numerators[s['label']]+=int((observed&ordered).sum())
    for lane,x in a['events'].items():
        proposed+=1
        y=b['events'].get(lane)
        i=int(lane);j=x['t']-2
        if not y or y['t']!=x['t'] or y['rgb']!=x['rgb'] or a['initial_rgb'][i]!=b['initial_rgb'][i]:
            miss+=1;continue
        err=float(np.max(np.abs(aa[:j+1,i]-ab[:j+1,i])))
        if err>2e-5 or any(np.max(np.abs(np.array(x[k])-y[k]))>3e-5 for k in ('state','poses','donor_action')):
            miss+=1;continue
        assert a['first'][i][:5]==b['first'][i][:5] and a['first'][i][4]==j+1
        pairs.append(dict(seed=seed,lane=i,t=x['t'],prefix_error=err,
            old=score(a,da,i,j),new=score(b,db,i,j)))
summary={}
for lab in ('old','new'):
    rs=[r[lab] for r in pairs]
    summary[lab]={k:sum(r[k] for r in rs) for k in ('xy20','xy10','held_pose','placed','actual_full')}
    for k in ('first_hold','all_held_steps','best_xy_mm','max_far_z_mm'):
        vals=[r[k] for r in rs if r[k] is not None]
        summary[lab]['median_'+k]=float(np.median(vals)) if vals else None
deltas={}
for k in ('first_hold','best_xy_mm','max_far_z_mm'):
    dif=[r['new'][k]-r['old'][k] for r in pairs if r['new'][k] is not None and r['old'][k] is not None]
    deltas[k]=dict(n=len(dif),median=float(np.median(dif)) if dif else None)
early={}
for t in (4,8,16,32):
    both=[r for r in pairs if all(t in r[c]['early'] for c in ('old','new'))]
    early[t]=dict(matched_still_held=len(both),xy_gain_mm=float(np.median([r['old']['early'][t]['xy_change_mm']-r['new']['early'][t]['xy_change_mm'] for r in both])) if both else None,
        z_gain_mm=float(np.median([r['new']['early'][t]['z_change_mm']-r['old']['early'][t]['z_change_mm'] for r in both])) if both else None)
print(json.dumps(dict(episodes=512,new_full_trajectory_matches=sum(old_matches),successes_read_from_traces=numerators,proposed=proposed,matched=len(pairs),unmatched=miss,models=rep['models'],
                      summary=summary,new_minus_old=deltas,shared_retained=early,rows=pairs)))
"""
review=(out['status']=='failed' and out['rc']==0 and row.get('reason')=='short evaluation terminal evidence: actual numerator missing')
out['posthoc_review_of_complete_traces']=review
if out['status']=='completed' or review:
    receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
    assert out['rc']==0 and receipt['passed'] and receipt['episodes']==512 and receipt['training_steps']==receipt['optimizer_steps']==0 and (art/'TEARDOWN_READY.json').exists()
    assert receipt['native_report_sha256']==hashlib.sha256((art/'NATIVE_REPORT.json').read_bytes()).hexdigest()
    p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],capture_output=True,text=True,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),timeout=90)
    if p.returncode:raise RuntimeError(p.stderr[-1400:])
    out.update(json.loads(p.stdout))
if out['status'] in ('failed','stopped','cancelled') and not review:
    for name in ('native.log','supervisor.log'):
        f=art/name
        if f.is_file():
            with f.open('rb') as fd:
                fd.seek(0,2);fd.seek(max(0,fd.tell()-2500));out[name]=fd.read().decode(errors='replace')
print(json.dumps(out))
