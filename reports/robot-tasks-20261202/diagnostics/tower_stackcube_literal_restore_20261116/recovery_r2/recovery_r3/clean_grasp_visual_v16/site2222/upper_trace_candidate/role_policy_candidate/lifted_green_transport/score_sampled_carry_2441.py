from pathlib import Path
import json
import os
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_sample_green_postlift_2441_2222_20261126'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==work.name),{})
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),rc=row.get('exit_code'))
if (art/'REPORT.json').is_file():
    out['scenes']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from collections import Counter
art=Path(sys.argv[1])
report=json.loads((art/'REPORT.json').read_bytes())
assert (art/'TEARDOWN_READY.json').is_file() and report['training_steps']==report['optimizer_steps']==0
assert len(report['scenes'])==32
steps=Counter();eps=Counter();firsts=np.zeros(6,dtype=int);by_seed=[];near_examples=[]
jaws=[];zy=[]
for s in report['scenes']:
    p=art/s['trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha']
    with np.load(p,allow_pickle=False) as z:h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    f=np.asarray(s['first'])
    t=np.arange(1,301)[:,None]
    firsts+=(f>0).sum(0)
    live=h['active']>.5
    supported=h['lower']>.5
    ordered=(f[:,0]>0)&(f[:,0]<=f[:,1])&(f[:,1]>0)&(f[:,1]<f[:,2])&(f[:,2]>0)&(f[:,2]<f[:,3])&(f[:,3]>0)&(f[:,3]<=f[:,4])
    after=live&ordered[None,:]&(t>=f[:,4])
    grip=after&(h['green_grip']>.5)&supported
    any_carry=live&(h['latch_before']>.5)&(h['green_grip']>.5)&supported
    near=grip&(h['xy']<=.020)
    target=grip&(h['top_pose']>.5)
    released=after&supported&(h['top_pose']>.5)&(h['top_load']>.5)&(h['jaw_clear']>.5)
    masks=dict(active=live,upper_latched=live&(h['latch_before']>.5),upper_latched_supported=live&(h['latch_before']>.5)&supported,
        any_held=any_carry,ordered_held=grip,at_or_above_goal_height=grip&(h['z']>=0),xy20=near,xy10=grip&(h['xy']<=.010),
        xyz20=near&(np.abs(h['z'])<=.020),target_pose=target,placed=released,success=live&(h['success']>.5),
        ordered_full=live&(h['success']>.5)&(f[:,5]>0)[None,:] & (t>=f[None,:,5]) & ordered[None,:])
    for k,m in masks.items():
        steps[k]+=int(m.sum());eps[k]+=int(m.any(0).sum())
    # Actions on row t were selected from the observation produced by row t-1.
    ready_before=target[:-1]&live[1:]
    jaws.extend(zip(h['sampled_jaw'][1:][ready_before].tolist(),h['mean_jaw'][1:][ready_before].tolist()))
    if grip.any():zy.extend(h['xy'][grip].tolist())
    for i in np.flatnonzero(near.any(0)):
        near_examples.append(dict(seed=s['seed'],lane=int(i),nearest_xy_mm=float(1000*h['xy'][:,i][grip[:,i]].min()),
            pose=bool(target[:,i].any()),placed=bool(released[:,i].any())))
    by_seed.append(dict(seed=s['seed'],lift=int(ordered.sum()),near20=int(near.any(0).sum()),pose=int(target.any(0).sum())))
print(json.dumps(dict(model=report['model'],episodes=1024,first_red_grip_red_lift_lower_green_grip_green_lift_full=firsts.tolist(),
    steps=dict(steps),episode_counts=dict(eps),closest_ordered_held_xy_mm=min(zy)*1000 if zy else None,
    measured_green_jaw_std=report['scenes'][0]['effective_std'][-1],max_logprob_error=max(s['logprob_error'] for s in report['scenes']),
    decisions_from_target=len(jaws),target_jaw_opening_half=sum(v[0]<0 for v in jaws),
    first_examples=near_examples[:20],by_seed=by_seed,clips=[dict(seed=s['seed'],**s['clip']) for s in report['scenes'] if s.get('clip')])))
"""
if (art/'REPORT.json').is_file():
    partial=json.loads((art/'REPORT.json').read_bytes())
    out['completed_seeds']=len(partial['scenes'])
if out['status']=='completed':
    proc=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=80)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1400:])
    out.update(json.loads(proc.stdout))
if out['status']=='failed':
    for path in (art/'native.log',art/'supervisor.log'):
        if path.is_file():
            with path.open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-2000));out[path.name]=f.read().decode(errors='replace')
print(json.dumps(out))
