import json
import os
from pathlib import Path
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_vertical_carry_1640_2222_20261126_r2'
art=work/'artifacts'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==work.name),{})
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),rc=row.get('exit_code'))
if (art/'REPORT.json').is_file():
    out['scenes']=len(json.loads((art/'REPORT.json').read_bytes())['scenes'])
code="""
import hashlib,json,sys
from pathlib import Path
import numpy as np
art=Path(sys.argv[1])
report=json.loads((art/'REPORT.json').read_bytes())
assert (art/'TEARDOWN_READY.json').is_file() and report['training_steps']==report['optimizer_steps']==0
by={(s['seed'],s['assist']):s for s in report['scenes']}
assert len(by)==16
def trace(s):
    p=art/s['trace']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha']
    with np.load(p,allow_pickle=False) as z:return {k:v for k,v in zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0))}
def case(g,i,t):
    h={k:v[t:,i] for k,v in g.items()}
    hold=(h['active']>.5)&(h['supported']>.5)&(h['green_grip']>.5)
    live=h['active']>.5
    xy=h['xy']*1000;z=h['z']*1000
    assert live.any()
    away=hold&(xy>20)
    return dict(held_controls=int(hold.sum()),height=bool((away&(z>=0)).any()),hover=bool((away&(z>=12)).any()),
        max_z_mm=float(z[away].max()) if away.any() else None,best_xy_mm=float(xy[hold].min()) if hold.any() else None,
        xy20=bool((hold&(xy<=20)).any()),xy10=bool((hold&(xy<=10)).any()),
        pose=bool((live&(h['top_pose']>.5)).any()),load=bool((live&(h['top_load']>.5)).any()),
        full=bool((live&(h['success']>.5)).any()),held_end=bool(hold[np.flatnonzero(live)[-1]]),
        controls_requested=int((h['vertical_target_add']>.0001).sum()),
        largest_command_xy_error_mm=float(h['horizontal_target_error'].max()*1000),
        largest_command_vertical_mm=float(h['vertical_target_add'].max()*1000))
rows=[];untouched=matched_home=baseline_lifts=assisted_lifts=0
for seed in sorted({k[0] for k in by}):
    a,b=by[seed,False],by[seed,True]
    ga,gb=trace(a),trace(b)
    for i in range(32):
        same_home=a['initial_rgb'][i]==b['initial_rgb'][i]
        matched_home+=same_home
        baseline_lifts+=bool(a['first'][i][3]);assisted_lifts+=bool(b['first'][i][3])
        x=a['records'].get(str(i));y=b['records'].get(str(i))
        if not x and not y:
            untouched+=bool(same_home and all(np.allclose(ga[k][:,i],gb[k][:,i],atol=3e-5,rtol=1e-5) for k in ga))
            continue
        row=dict(seed=seed,lane=i,matched=False);rows.append(row)
        if not x or not y or x['t']!=y['t'] or not same_home:continue
        j=x['t']-1
        prefix=(x['rgb']==y['rgb'] and all(np.allclose(x[k],y[k],rtol=1e-5,atol=3e-5) for k in ['poses','state','original_action'])
                and all(np.allclose(ga[k][:j,i],gb[k][:j,i],rtol=1e-5,atol=3e-5) for k in ga))
        if not prefix:continue
        row.update(matched=True,t=j+1,native=case(ga,i,j),assisted=case(gb,i,j),windows={})
        for n in [4,8,16,32,64]:
            if j+n>300:continue
            stop=j+n
            h1,h2=ga,gb
            held=all(np.all((g['active'][j:stop,i]>.5)&(g['green_grip'][j:stop,i]>.5)&(g['supported'][j:stop,i]>.5)) for g in (h1,h2))
            alive=all(np.all(g['active'][j:stop,i]>.5) for g in (h1,h2))
            row['windows'][n]=dict(both_held=bool(held),both_active=bool(alive),
                added_physical_height_mm=float(1000*(h2['z'][stop-1,i]-h1['z'][stop-1,i])),
                horizontal_improvement_mm=float(1000*(h1['xy'][stop-1,i]-h2['xy'][stop-1,i])),
                return_gain=float(.95**np.arange(n)@(h2['reward'][j:stop,i]-h1['reward'][j:stop,i])))
used=[r for r in rows if r['matched']]
summary={}
for mode in ('native','assisted'):
    cases=[r[mode] for r in used]
    summary[mode]={k:sum(v[k] for v in cases) for k in ('height','hover','xy20','xy10','pose','load','full','held_end')}
    summary[mode]['best_xy_mm']=min((v['best_xy_mm'] for v in cases if v['best_xy_mm'] is not None),default=None)
    summary[mode]['max_cmd_xy_error_mm']=max((v['largest_command_xy_error_mm'] for v in cases),default=None)
stats={}
for n in [4,8,16,32,64]:
    v=[r['windows'][n] for r in used if n in r['windows']]
    hs=[x for x in v if x['both_held']]
    alive=[x for x in v if x['both_active']]
    stats[n]=dict(both_held=len(hs),both_active=len(alive),physically_higher_by_10mm=sum(x['added_physical_height_mm']>=10 for x in hs),
        median_height_mm=float(np.median([x['added_physical_height_mm'] for x in hs])) if hs else None,
        median_xy_gain_mm=float(np.median([x['horizontal_improvement_mm'] for x in hs])) if hs else None,
        positive_return=sum(x['return_gain']>0 for x in alive),median_return=float(np.median([x['return_gain'] for x in alive])) if alive else None)
print(json.dumps(dict(paired_homes=256,identical_home=matched_home,unchanged=untouched,matched=len(used),baseline_lifts=baseline_lifts,
    assisted_lifts=assisted_lifts,model=report['model'],summary=summary,windows=stats,rows=rows)))
"""
if out['status']=='completed':
    proc=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1600:])
    out.update(json.loads(proc.stdout))
if out['status']=='failed':
    for path in (art/'native.log',art/'supervisor.log'):
        if path.is_file():
            with path.open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-2000));out[path.name]=f.read().decode(errors='replace')
print(json.dumps(out))
