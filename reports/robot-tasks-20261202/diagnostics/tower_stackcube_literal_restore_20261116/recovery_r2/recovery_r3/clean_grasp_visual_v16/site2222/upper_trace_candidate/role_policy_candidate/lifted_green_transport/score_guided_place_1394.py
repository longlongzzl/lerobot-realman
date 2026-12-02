from pathlib import Path
import json
import os
import subprocess

base=Path('/data4/py')
work=base/'eval_tower_guided_place_1394_2222_20261127'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==work.name),{})
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),rc=row.get('exit_code'))
if (art/'REPORT.json').is_file():
    out['completed_seeds']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code="""
import json,hashlib,sys
from pathlib import Path
import numpy as np
art=Path(sys.argv[1])
base=Path('/data4/py/eval_tower_height_contact_1394_2222_20261127/artifacts')
reps=[json.loads((a/'REPORT.json').read_bytes()) for a in (art,base)]
assert reps[0]['model']==reps[1]['model'] and all(r['training_steps']==r['optimizer_steps']==0 for r in reps)
fixed=Path('/data4/py/eval_tower_green_postlift_1394_fixed_2222_20261126/artifacts')
formal=json.loads((fixed/'REPORT.json').read_bytes())
assert formal['model']==reps[0]['model']
for folder,episodes in [(art,512),(base,512),(fixed,256)]:
    receipt=json.loads((folder/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes']==episodes and receipt['training_steps']==receipt['optimizer_steps']==0
groups=[{(s['seed'],s['assist']):s for s in r['scenes']} for r in reps]
def read(folder,s):
    p=folder/s['trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha']
    with np.load(p,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
def same_obs(a,b):
    return a['t']==b['t'] and a['rgb']==b['rgb'] and all(np.allclose(a[k],b[k],rtol=1e-5,atol=3e-5) for k in ('poses','state'))
def score(s,g,i,j):
    live=g['active'][j:,i]>.5
    lower=g['supported'][j:,i]>.5
    grip=g['green_grip'][j:,i]>.5
    held=live&grip&lower
    xy=g['xy'][j:,i]*1000
    z=g['z'][j:,i]*1000
    pose=g['top_pose'][j:,i]>.5
    loaded=g['top_load'][j:,i]>.5
    first=s['first'][i]
    free=(g['jaw_clear'][j:,i]>.5) if 'jaw_clear' in g else (g['good'][j:,i]>.5)
    shift=1000*np.hypot(g['red_x'][j:,i]-g['red_x'][j-1,i],g['red_y'][j:,i]-g['red_y'][j-1,i])
    terminal=live&(g['success'][j:,i]>.5)
    proper=bool(terminal.any() and all(first) and first==sorted(first))
    low=live&grip&(g['base_pose'][j:,i]>.5)&loaded&(xy>.020*1000)&(z<0)
    return dict(proper_full=proper,side_contact=bool(low.any()),
        red_shift_at_full_mm=float(shift[np.flatnonzero(terminal)[0]]) if proper else None,whole=bool((live&(g['success'][j:,i]>.5)).any()),ordered=all(first) and first==sorted(first),
        xy20=bool((held&(xy<=20)).any()),xy10=bool((held&(xy<=10)).any()),
        pose=bool((live&pose).any()),load=bool((live&loaded).any()),placed=bool((live&pose&loaded&free&lower).any()),
        good=bool((live&loaded&(g['good'][j:,i]>.5)).any()),min_xy_mm=float(xy[held].min()) if held.any() else None,
        max_z_mm=float(z[held].max()) if held.any() else None)
def returns(a,b,i,j):
    result={}
    for n in (4,8,16,32,64,96):
        if j+n>300 or not all(np.all(g['active'][j:j+n,i]>.5) for g in (a,b)):continue
        result[n]=float(.95**np.arange(n)@(b['reward'][j:j+n,i]-a['reward'][j:j+n,i]))
    return result
rows=[];home=0;unchanged=0
for seed in range(30001,30009):
    a,b=groups[0][seed,False],groups[0][seed,True]
    ref=groups[1][seed,False]
    ga,gb,native=read(art,a),read(art,b),read(base,ref)
    initial=[a['initial_rgb'][i]==b['initial_rgb'][i]==ref['initial_rgb'][i] for i in range(32)]
    home+=sum(initial)
    common=['active','red_lift','supported','green_grip','green_bottom','xy','z','top_pose','top_load','good','success','reward','jaw']
    def same_trace(x,y,i,end):
        return all(np.allclose(x[k][:end,i],y[k][:end,i],rtol=1e-5,atol=3e-5) for k in common)
    for i in range(32):
        x=a['records'].get(str(i));y=b['records'].get(str(i))
        if not x and not y:
            unchanged+=bool(initial[i] and same_trace(ga,gb,i,300) and same_trace(ga,native,i,300))
            continue
        fs=next(sc for sc in formal['scenes'] if sc['seed']==seed)
        f=[fs['first_ticks'][k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
        if not all(f) or f!=sorted(f):continue
        assert fs['first_rgb_sha256'][i]==ref['initial_rgb'][i]
        row=dict(seed=seed,lane=i,matched=False)
        rows.append(row)
        if not x or not y or not initial[i] or not same_obs(x,y):continue
        j=x['t']-1
        if not (same_trace(ga,gb,i,j) and same_trace(ga,native,i,j)):continue
        row.update(matched=True,t=j+1,native=score(ref,native,i,j),guide=score(a,ga,i,j),opened=score(b,gb,i,j),
            guide_return_vs_native=returns(native,ga,i,j),opened_return_vs_native=returns(native,gb,i,j))
        at=a['release_observations'].get(str(i));bt=b['release_observations'].get(str(i))
        row['ready_guide']=bool(at);row['ready_open']=bool(bt)
        row['matched_release']=bool(at and bt and same_obs(at,bt) and np.allclose(at['mu'],bt['mu'],atol=2e-5) and same_trace(ga,gb,i,at['t']-1))
        if row['matched_release']:
            k=at['t']-1
            row.update(release_t=k+1,native_jaw_at_goal=at['mu'][7],
                       native_jaw_next8=ga['native_jaw'][k:k+8,i].tolist(),open_return_vs_native_jaw=returns(ga,gb,i,k))
used=[r for r in rows if r['matched']]
summary={m:{k:sum(bool(r[m][k]) for r in used) for k in ('xy20','xy10','pose','load','placed','good','whole','ordered','proper_full','side_contact')}
    for m in ('native','guide','opened')}
def ds(key):
    groups={}
    for h in (4,8,16,32,64,96):
        x=[r[key][h] for r in used if h in r.get(key,{})]
        if x:groups[h]=dict(n=len(x),positive=sum(v>0 for v in x),median=float(np.median(x)))
    return groups
print(json.dumps(dict(model=reps[0]['model'],paired_homes=256,identical_home=home,unchanged=unchanged,matched=len(used),
    ready_guide=sum(r['ready_guide'] for r in used),ready_open=sum(r['ready_open'] for r in used),
    matched_release=sum(r['matched_release'] for r in used),summary=summary,
    guide_vs_native=ds('guide_return_vs_native'),open_vs_guide=ds('open_return_vs_native_jaw'),rows=rows)))
"""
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
