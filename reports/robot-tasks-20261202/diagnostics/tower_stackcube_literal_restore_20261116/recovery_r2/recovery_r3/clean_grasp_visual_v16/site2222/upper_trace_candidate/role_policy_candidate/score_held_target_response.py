from pathlib import Path
import json
import os
import subprocess

base=Path('/data4/py')
work=base/'diag_tower_held_goal_response_1640_2222_20261126'
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==work.name),{})
art=work/'artifacts'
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
by={(s['seed'],s['sign']):s for s in report['scenes']}
assert len(by)==8
rows=[]
same_home=unforked_matches=both_intervened=0
def trace(scene):
    path=art/scene['trace']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['sha']
    with np.load(path,allow_pickle=False) as z:return z['start'],z['values']
def signed(a,b,sl,axis):return float((b[sl]-a[sl])@axis)*1000.
for seed in sorted({x[0] for x in by}):
    a,b=by[seed,-1],by[seed,1]
    sa,ta=trace(a);sb,tb=trace(b)
    for i in range(32):
        home=a['initial_rgb'][i]==b['initial_rgb'][i] and np.allclose(sa[i],sb[i],atol=2e-5,rtol=0)
        same_home+=home
        x,y=a['records'].get(str(i)),b['records'].get(str(i))
        if not x and not y:
            unforked_matches+=bool(home and np.allclose(ta[:,i],tb[:,i],atol=2e-5,rtol=1e-5))
            continue
        both_intervened+=bool(x and y)
        case=dict(seed=seed,lane=i,matched=False)
        rows.append(case)
        if not x or not y or not home or x['t']!=y['t']:continue
        t=x['t']-1
        prefix=all(np.allclose(x[k],y[k],atol=2e-5,rtol=1e-5) for k in ('state','poses','action','axis'))
        prefix &= x['image']==y['image'] and np.allclose(ta[:t,i],tb[:t,i],atol=2e-5,rtol=1e-5)
        if not prefix:continue
        a0,b0=ta[t,i],tb[t,i]
        ax=np.asarray(x['axis'])
        shift=signed(a0,b0,slice(5,7),ax)
        shift_blue=signed(a0,b0,slice(8,10),ax)
        other=max(np.linalg.norm(b0[k:k+3]-a0[k:k+3]) for k in (11,14))*1000
        clean=all(z[0]>.5 and z[1]>.5 and z[2]>.5 and z[3]<.5 and z[4]<.5 for z in (a0,b0))
        strict=bool(clean and 58<shift<62 and 58<shift_blue<62 and other<1)
        case.update(prefix=True,actual_shift_mm=shift,blue_shift_mm=shift_blue,initial_green_tcp_delta_mm=float(other),
                    original_60mm_screen=strict,initial_contact_free_and_supported=bool(clean))
        # Use the measured target displacement as a continuous exposure. Keep the original 60 +/- 2 mm screen too.
        if not (clean and shift>0 and shift_blue>0 and other<1):continue
        moved=np.linalg.norm(np.asarray(x['support_yx'])-np.asarray(y['support_yx']))
        armL2=float(np.linalg.norm(tb[t+1,i,17:24]-ta[t+1,i,17:24]))
        case.update(matched=True,t=t+1,synthetic_support_shift_px=float(moved),visible=min(x['support_visibility'],y['support_visibility']),
            image_changed=x['image_after']!=y['image_after'],arm_action_change=armL2,windows={})
        for h in (1,4,8,16,32):
            seg=[u[t:t+h+1,i] for u in (ta,tb)]
            # Require continued bilateral green grip, an intact base and no finger/base or green/base collision.
            intact=all(np.all(z[:,:3]>.5) and np.all(z[:,3:5]<.5) for z in seg)
            aa,bb=ta[t+h,i],tb[t+h,i]
            case['windows'][h]=dict(clean=bool(intact),
                green_follow_mm=signed(aa,bb,slice(11,13),ax)-signed(a0,b0,slice(11,13),ax),
                tcp_follow_mm=signed(aa,bb,slice(14,16),ax)-signed(a0,b0,slice(14,16),ax))
usable=[r for r in rows if r['matched']]
windows={}
for h in (1,4,8,16,32):
    vals=[r['windows'][h]['green_follow_mm'] for r in usable if r['windows'][h]['clean']]
    strict=[r['windows'][h]['green_follow_mm'] for r in usable if r['original_60mm_screen'] and r['windows'][h]['clean']]
    windows[h]=dict(n=len(vals),original_60mm_n=len(strict),original_60mm_median_mm=float(np.median(strict)) if strict else None,
        towards_over_1mm=sum(v>1 for v in vals),away_over_1mm=sum(v<-1 for v in vals),
        median_mm=float(np.median(vals)) if vals else None,min_mm=min(vals) if vals else None,max_mm=max(vals) if vals else None)
print(json.dumps(dict(paired_homes=128,same_home=int(same_home),unforked_matches=unforked_matches,both_intervened=both_intervened,
    physically_matched=len(usable),windows=windows,model=report['model'],rows=rows)))
"""
if out['status']=='completed':
    proc=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=55)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1400:])
    out.update(json.loads(proc.stdout))
if out['status']=='failed':
    for path in (art/'native.log',art/'supervisor.log'):
        if path.is_file():
            with path.open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-2100));out[path.name]=f.read().decode(errors='replace')
print(json.dumps(out))
