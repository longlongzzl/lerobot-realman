"""Test a dimension-based proximity flag against actual low side contact and successful stacking."""
from pathlib import Path
import os,subprocess

base=Path('/data4/py')
paths=[base/n/'artifacts' for n in ('eval_tower_green_postlift_1394_fixed_2222_20261126','eval_tower_height_contact_1394_2222_20261127','eval_tower_guided_place_1394_2222_20261127')]
code="""
from pathlib import Path
import sys,hashlib,json
import numpy as np
fixed,height,guide=map(Path,sys.argv[1:])
reports=[json.loads((p/'REPORT.json').read_bytes()) for p in (fixed,height,guide)]
assert len(set(v['model'] for v in reports))==1
for p,n in [(fixed,256),(height,512),(guide,512)]:
    rec=json.loads((p/'EVALUATION_RECEIPT.json').read_bytes())
    assert rec['passed'] and rec['training_steps']==rec['optimizer_steps']==0 and rec['episodes']==n
radius=np.sqrt(2)*(.020+.015)
rows=[]
for f in reports[0]['scenes']:
    seed=f['seed']
    for mode,folder,rep,assist in [('native',height,reports[1],False),('height',height,reports[1],True),
             ('guided',guide,reports[2],False),('guided_open',guide,reports[2],True)]:
        sc=next(s for s in rep['scenes'] if s['seed']==seed and s['assist']==assist)
        p=folder/sc['trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==sc['sha']
        with np.load(p,allow_pickle=False) as z:h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        assert sc['initial_rgb']==f['first_rgb_sha256']
        for i in range(32):
            chron=[f['first_ticks'][k][i] for k in ['red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10']]
            if not all(chron) or chron!=sorted(chron):continue
            assert sc['first'][i][3]==chron[4]
            start=chron[4]-1
            v={k:x[start:,i] for k,x in h.items()}
            live=v['active']>.5;held=v['green_grip']>.5
            supported=v['supported']>.5;base_pose=v['base_pose']>.5
            loaded=v['green_red_N']>.05
            # A horizontal bounding radius for two upright cubes in arbitrary yaw. This is
            # an approach diagnostic; the simulation force below defines a real contact.
            side=live&held&base_pose&loaded&(v['xy']>.020)&(v['z']<0)
            low=v['green_bottom']<v['red_z']+.020
            alert=live&held&supported&~loaded&(v['xy']>.020)&(v['xy']<=radius)&low
            onset=np.flatnonzero(side&~np.r_[False,side[:-1]])
            first=int(onset[0]) if len(onset) else None
            idx=np.flatnonzero(alert)
            early=[] if first is None else [int(t) for t in idx if 1<=first-t<=5 and held[t:first+1].all()]
            full=bool(sc['first'][i][4] and (live&(v['success']>.5)).any())
            ordinary=live&supported&loaded&(v['top_pose']>.5)
            tilt=v['red_up_z']<np.cos(np.pi/6)
            shift=1000*np.hypot(v['red_x']-v['red_x'][0],v['red_y']-v['red_y'][0])
            near=slice(max(0,first-2),first+6) if first is not None else slice(0,0)
            rows.append(dict(mode=mode,seed=seed,lane=i,side=bool(len(onset)),alert=bool(len(idx)),
                warned_in_previous_five=bool(early),lead_controls=first-early[0] if early else None,
                no_side_with_alert=bool(len(idx) and not len(onset)),full=full,alert_ever=int(alert.sum()),
                true_top_contact=int(ordinary.sum()),top_contact_before_open=int((ordinary&held).sum()),
                earlier_alert_in_full=bool(full and len(idx)),side_in_full=bool(full and len(onset)),
                any_toppled=bool((live&tilt).any()),tilt_on_first_side=bool(tilt[near].any()),
                red_shift20_while_held=bool((live&held&(shift>20)).any()),
                toppled_in_full=bool(full and (live&tilt).any())))
summary={}
for mode in ['native','height','guided','guided_open']:
    sub=[r for r in rows if r['mode']==mode]
    summary[mode]=dict(n=len(sub),**{k:sum(r[k] for r in sub) for k in ('side','alert','warned_in_previous_five','no_side_with_alert','full',
        'earlier_alert_in_full','side_in_full','true_top_contact','top_contact_before_open','any_toppled',
        'tilt_on_first_side','red_shift20_while_held','toppled_in_full')})
assert summary['native']['side']==6 and summary['guided_open']['full']==7
print(json.dumps(dict(nominal_side_radius_mm=1000*radius,summary=summary,rows=rows)))
"""
r=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,*map(str,paths)],capture_output=True,text=True,
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=100)
if r.returncode:raise RuntimeError(r.stderr[-1300:])
print(r.stdout.strip())
