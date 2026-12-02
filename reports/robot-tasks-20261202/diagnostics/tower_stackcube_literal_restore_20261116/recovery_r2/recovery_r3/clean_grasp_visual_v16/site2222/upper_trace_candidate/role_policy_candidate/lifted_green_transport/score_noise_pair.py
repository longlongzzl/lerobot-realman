"""Only compare identical camera/state/action prefixes up to the actual green lift."""
from pathlib import Path
import json,os,subprocess

base=Path('/data4/py')
job='diag_tower_pair_upper_noise_1640_2222_20261126'
art=base/job/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((r for r in map(json.loads,f) if r['id']==job),{})
out=dict(status=row.get('status','occupied'),gpu=row.get('gpu'),rc=row.get('exit_code'))
report=art/'REPORT.json'
if report.exists():
    rep=json.loads(report.read_bytes())
    out['groups']=sum(x['control']=='sample' for x in rep['scenes'])
    out['scenes']=len(rep['scenes'])
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np
art=Path(sys.argv[1])
def read(row):
    path=art/row['trace'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha']
    with np.load(path,allow_pickle=False) as z:
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0))),z['issued'].copy()
def outcomes(sc,h,i,L):
    end=sc['end'][i]
    grip=(h['active'][L:end,i]>.5)&(h['lower'][L:end,i]>.5)&(h['green_grip'][L:end,i]>.5)
    assert grip[0]
    stops=np.flatnonzero(~grip)
    count=int(stops[0]) if len(stops) else len(grip)
    xy=h['xy'][L:end,i]
    return dict(first_hold=count,end_from_lift=len(grip),retained_end=bool(grip[-1]),
        upper_xy20=bool((grip&(xy<=.02)).any()),upper_pose=bool((grip&(h['top_pose'][L:end,i]>.5)).any()),
        full=bool((h['success'][L:end,i]>.5).any()),best_xy_mm=float(xy[grip].min()*1000),
        max_z_mm=float(h['z'][L:end,i][grip].max()*1000),
        remaining_after_qualification=len(grip)-1,hold_steps=int(grip.sum()))
rep=json.loads((art/'REPORT.json').read_bytes())
assert rep['optimizer_steps']==rep['training_steps']==0
groups={}
for sc in rep['scenes']:groups.setdefault(sc['seed'],{})[sc['control']]=sc
rows=[]
for seed,branch in groups.items():
    if len(branch)!=3:continue
    h={k:read(v) for k,v in branch.items()}
    baseline=branch['sample']
    for key,x in baseline['captures'].items():
        i=int(key);L=x['tick']-2
        assert baseline['first'][i][4]==L+1 and L>=0
        scs={}
        for c in ('jaw_mean','arm_mean'):
            other=branch[c];y=other['captures'].get(key)
            if not y or y['tick']!=x['tick']:continue
            diff=float(abs(h[c][1][:L+1,i]-h['sample'][1][:L+1,i]).max())
            matched=baseline['initial_rgb'][i]==other['initial_rgb'][i] and x['rgb']==y['rgb'] and diff<=2e-5 and all(
                np.max(np.abs(np.array(x[k])-np.array(y[k])))<=3e-5 for k in ('state','poses','mean','sampled'))
            if matched:scs[c]=outcomes(other,h[c][0],i,L)
        rows.append(dict(seed=seed,lane=i,baseline=outcomes(baseline,h['sample'][0],i,L),paired=scs))
def summary(c,intersection):
    subset=[(r['baseline'],r['paired'][c]) for r in rows if c in r['paired'] and (not intersection or len(r['paired'])==2)]
    delta=[b['first_hold']-a['first_hold'] for a,b in subset]
    if not subset:return dict(n=0)
    return dict(n=len(subset),hold_median=[float(np.median([x[j]['first_hold'] for x in subset])) for j in (0,1)],
        paired_hold_gain_median=float(np.median(delta)),longer=sum(v>0 for v in delta),shorter=sum(v<0 for v in delta),
        best_xy_median_mm=[float(np.median([x[j]['best_xy_mm'] for x in subset])) for j in (0,1)],
        paired_best_xy_gain_median_mm=float(np.median([a['best_xy_mm']-b['best_xy_mm'] for a,b in subset])),
        upper_xy20=[sum(x[j]['upper_xy20'] for x in subset) for j in (0,1)],
        pose=[sum(x[j]['upper_pose'] for x in subset) for j in (0,1)],
        full=[sum(x[j]['full'] for x in subset) for j in (0,1)])
print(json.dumps(dict(model=rep['model'],episodes=len(rep['scenes'])*32,baseline_episodes=sum(32 for x in rep['scenes'] if x['control']=='sample'),
    candidates=len(rows),per_pair={c:summary(c,False) for c in ('jaw_mean','arm_mean')},
    common={c:summary(c,True) for c in ('jaw_mean','arm_mean')},rows=rows)))
"""
if out['status']=='completed':
    assert out['groups']==32 and (art/'TEARDOWN_READY.json').is_file()
    p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        capture_output=True,text=True,timeout=160,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    if p.returncode:raise RuntimeError(p.stderr[-1200:])
    out.update(json.loads(p.stdout))
if out['status'] in ('failed','cancelled','stopped'):
    for name in ('native.log','supervisor.log'):
        if (art/name).is_file():
            with (art/name).open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-2400));out[name]=f.read().decode(errors='replace')
print(json.dumps(out))
