"""Score matched native and adjusted visual support centers on original natural HOME episodes."""
import os
import subprocess

worker = """
import hashlib
import json
from pathlib import Path
import numpy as np

base=Path('/data4/py')
old=base/'eval_tower_green_postlift_2050_fixed_2222_20261126/artifacts'
new=base/'eval_tower_support_center_2050_2222_20261127/artifacts'
read=lambda path:json.loads(path.read_bytes())
for folder,n in [(old,256),(new,512)]:
    receipt=read(folder/'EVALUATION_RECEIPT.json')
    assert receipt['passed'] and receipt['episodes']==n and receipt['training_steps']==receipt['optimizer_steps']==0
original,report=read(old/'REPORT.json'),read(new/'REPORT.json')
assert original['model']==report['model'] and original['iteration']==report['iteration']==2050

def unpack(folder,scene,field):
    suffix='action_sha' if field=='action_trace' else field+'_sha'
    path=folder/scene[field]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene[suffix]
    with np.load(path,allow_pickle=False) as z:
        if field=='action_trace':
            return z['actions']
        return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))

def measure(scene,h,ledger,i,L):
    end=scene['original_episode_end_steps'][i]
    t=np.arange(1,end+1)
    sig={k:v[:end,i] for k,v in h.items()}
    pos={k:v[:end,i] for k,v in ledger.items()}
    live=(sig['active']>.5)&(t>=L)
    holding=live&(sig['grip']>.5)&(sig['supported']>.5)
    assert holding[L-1]
    lost=np.flatnonzero(~holding[L-1:])
    length=int(lost[0]) if len(lost) else end-L+1
    last=L+length-2
    xy=1000*sig['xy']
    stages=[scene['first_ticks'][k][i] for k in (
        'red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10','carried_full20')]
    full=bool(all(stages) and stages==sorted(stages) and scene['success_flags'][i])
    return dict(first_hold=length,best_xy=float(xy[holding].min()),end_first_xy=float(xy[last]),
        end_first_z=float(1000*sig['z'][last]),xy20=bool((holding&(xy<=20)).any()),
        xy10=bool((holding&(xy<=10)).any()),pose=bool((holding&(sig['top_pose']>.5)).any()),
        height_away=bool((holding&(xy>=20)&(sig['z']>=0)).any()),
        released_stable=bool((live&(sig['good']>.5)&(sig['top_load']>.5)).any()),full=full,
        any_low_side=bool((live&(sig['grip']>.5)&(sig['base_pose']>.5)&(pos['green_red_N']>.05)&(xy>20)&(sig['z']<0)).any()),
        windows={str(k):float(xy[L-1+k]) for k in (1,4,8,16,32,64) if k<length})

rows=[]
native_matches=0
unchanged=0
max_native_error=0.
for orig in original['scenes']:
    pair=[next(s for s in report['scenes'] if s['seed']==orig['seed'] and s['condition']==tag) for tag in ('native','adjusted')]
    a,b=pair
    assert orig['first_rgb_sha256']==a['first_rgb_sha256']==b['first_rgb_sha256']
    assert orig['first_ticks']==a['first_ticks'] and orig['success_flags']==a['success_flags']
    ho,po=(unpack(old,orig,k) for k in ('upper_trace','contact_ledger'))
    ha,pa,aa=(unpack(new,a,k) for k in ('upper_trace','contact_ledger','action_trace'))
    hb,pb,ab=(unpack(new,b,k) for k in ('upper_trace','contact_ledger','action_trace'))
    for x,y in [(ho,ha),(po,pa)]:
        assert set(x)==set(y)
        max_native_error=max(max_native_error,max(float(np.abs(x[k]-y[k]).max()) for k in x))
    native_matches+=len(orig['success_flags'])
    assert np.array_equal(aa[:,:,:8],aa[:,:,8:16])
    unselected=ab[:,:,16]<.5
    assert np.array_equal(ab[:,:,:8][unselected],ab[:,:,8:16][unselected])
    assert np.all(ab[:,:,17]<=ab[:,:,16])
    for i in range(32):
        key=str(i)
        if key not in a['forks'] or key not in b['forks']:
            assert (key in a['forks'])==(key in b['forks'])
            unchanged+=1
            continue
        A,B=a['forks'][key],b['forks'][key]
        L=A['completed_controls']
        assert L==orig['first_ticks']['carried_green_lift10'][i]
        j=L
        diff=max(float(np.abs(aa[:j,i,:8]-ab[:j,i,:8]).max()),
            max(float(np.abs(ha[k][:j,i]-hb[k][:j,i]).max()) for k in ha),
            max(float(np.abs(pa[k][:j,i]-pb[k][:j,i]).max()) for k in pa))
        matched=(L==B['completed_controls'] and A['rgb']==B['rgb'] and diff<2e-5
            and all(np.allclose(A[k],B[k],atol=2e-5,rtol=0) for k in ('state','physics','base_action','new_action')))
        if not matched:
            rows.append(dict(seed=orig['seed'],lane=i,matched=False,diff=diff))
            continue
        native=measure(a,ha,pa,i,L)
        corrected=measure(b,hb,pb,i,L)
        delta=native['best_xy']-corrected['best_xy']
        rows.append(dict(seed=orig['seed'],lane=i,matched=True,prefix_error=diff,lift=L,
            first_action_change=float(np.max(np.abs(ab[j,i,:8]-aa[j,i,:8]))),
            applied_controls=int((ab[:,i,17]>.5).sum()),
            native=native,corrected=corrected,best_improvement_mm=delta))
assert native_matches==256 and max_native_error<2e-5
matched=[r for r in rows if r['matched']]
assert len(rows)==12 and len(matched)==12 and unchanged==244
summary={}
for name in ('native','corrected'):
    group=[r[name] for r in matched]
    summary[name]=dict(n=len(group),median_best_xy=float(np.median([v['best_xy'] for v in group])),
        closest_xy=min(v['best_xy'] for v in group),median_first_hold=float(np.median([v['first_hold'] for v in group])),
        **{k:sum(v[k] for v in group) for k in ('xy20','xy10','height_away','pose','released_stable','full','any_low_side')})
windows={}
for k in ('1','4','8','16','32','64'):
    vals=[r['native']['windows'][k]-r['corrected']['windows'][k] for r in matched
        if k in r['native']['windows'] and k in r['corrected']['windows']]
    windows[k]=dict(n=len(vals),median=float(np.median(vals)) if vals else None,
        better1=sum(x>1 for x in vals),worse1=sum(x< -1 for x in vals))
gain=[r['best_improvement_mm'] for r in matched]
print(json.dumps(dict(model=report['model'],natural_home_pairs=native_matches,native_trajectory_error=max_native_error,
    unaffected_before_any_lift=unchanged,matched=len(matched),summary=summary,matched_windows=windows,
    paired_best_gain_mm=float(np.median(gain)),better5=sum(x>5 for x in gain),worse5=sum(x< -5 for x in gain),rows=rows)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',worker],capture_output=True,text=True,
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},timeout=90)
if p.returncode:raise RuntimeError(p.stderr[-1800:])
print(p.stdout.strip())
