import os,subprocess
code="""
from pathlib import Path
import json,hashlib,numpy as np
base=Path('/data4/py')
orig=(base/'codex_tower_current').resolve()
assert orig.name=='codex_tower_green_postlift_red_topple_s1_2222_20261127_r1'
files=['literal_two_placements.py','green_carry_reward.py','full_task_contract.py','reference/task_source.py','inputs/task_source_frozen.py']
proof={n:hashlib.sha256((orig/n).read_bytes()).hexdigest() for n in files if (orig/n).is_file()}
out={}
for grp in ['fixed','heldout']:
    art=base/('eval_tower_red_topple_2441_'+grp+'_2222_20261127')/'artifacts'
    r=json.loads((art/'REPORT.json').read_bytes());receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0 and r['model']=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
    rows=[]
    for s in r['scenes']:
        f=art/s['upper_trace'];assert hashlib.sha256(f.read_bytes()).hexdigest()==s['upper_trace_sha']
        with np.load(f,allow_pickle=False) as z:c=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        for lane,end in enumerate(s['original_episode_end_steps']):
            events=[s['first_ticks'][k][lane] for k in ['red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10']]
            if not all(events) or events!=sorted(events):continue
            a=events[-1]-1
            valid=(c['active'][:end,lane]>.5)&(c['grip'][:end,lane]>.5)&(c['supported'][:end,lane]>.5)
            assert valid[a]
            b=a+1
            while b<end and valid[b]:b+=1
            xy=c['xy'][a:b,lane].astype('float64')*1000
            rows.append([float(xy[0]),float(xy.min()),float(xy[0]-xy.min()),float(xy[-1]-xy.min()),b-a,float(xy[-1]-xy[0])])
    x=np.array(rows);p={str(k):v for k,v in zip(['start_xy_mm','best_xy_mm','gain_mm','regression_since_best_mm','hold_steps_including_lift_tick','end_minus_start_xy_mm'],np.round(np.percentile(x,[0,25,50,75,100],axis=0).T,2).tolist())}
    out[grp]=dict(n=len(x),percentiles_0_25_50_75_100=p,improvement_at_least_mm={str(k):int(sum(x[:,2]>=k)) for k in [1,5,10,20,40,60]},closest_within_mm={str(k):int(sum(x[:,1]<=k)) for k in [10,20,30,40,50,75,100]},at_least_20mm_gain_then_10mm_retreat=int(sum((x[:,2]>=20)&(x[:,3]>=10))),did_not_gain_5mm=int(sum(x[:,2]<5)),hold_steps_at_least={str(k):int(sum(x[:,4]>=k)) for k in [11,21,51,101]})
print(json.dumps(dict(reference_sha=proof,cohort=out)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
if p.returncode:raise ValueError(p.stderr)
print(p.stdout.strip())

