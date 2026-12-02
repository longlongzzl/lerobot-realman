from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'pen_xy_research12h_20261122'))
from sample_analysis import quality
from quality import Quality

def records(file):
    with np.load(file) as data:
        if file.name.startswith('eval_'):
            return {k[9:]:data[k] for k in data if k.startswith('original_')}
        return {k:data[k] for k in data}

def describe(a):
    a=np.asarray(a)
    if not a.size:return None
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()))

def first(mask):
    t=np.flatnonzero(mask)
    return int(t[0]) if t.size else None

def measure(seed,a):
    rows=quality(seed,a)
    command=(a.get('action',a.get('mean'))[:-1 if 'mean' in a else None,...,-1].clip(-1,1)+1)/2
    actual=a['gripper_closed_fraction']
    force=a['robot_pen_force']
    at_grasp=[]
    for i,row in enumerate(rows):
        t=first(a['is_grasped'][:,i])
        contact=first(force[:,i]>=.05)
        aligned=(a['grasp_target_dist'][:,i]<=.002)&(a['approach_down_score'][:,i]>=.98)&(a['tcp_jaw_to_pen_perp_score'][:,i]>=.95)
        tc=first(aligned)
        row.update(first_2mm=tc,first_hold=t,peak_command=float(command[:,i].max()),peak_measured=float(actual[:,i].max()),max_force_N=float(force[:,i].max()),
            first_2mm_command=None if tc is None or tc>=len(command) else float(command[tc,i]),native_end_held=bool(a['is_grasped'][-1,i]))
        if t is not None:
            ref=a['pen'][contact-1,i] if contact is not None and contact>0 else None
            disp=None if ref is None else float(np.linalg.norm((a['pen'][t,i]-ref)[:3])*1000)
            row.update(first_displacement_mm=disp,actual_at_hold=float(actual[t,i]),last_contactfree_tick=None if ref is None else contact-1)
            if 'native_clean' in a:row['training_clean_at_first_hold']=bool(a['native_clean'][t,i])
            at_grasp.append(row)
    flags=['approach','open_le10pct_before15','ready','any_close','close_ready','contact','any_held','clean_first','clean_retained','retained_sequence','native_end_held']
    counts={k:sum(int(r[k]) for r in rows) for k in flags}
    counts['reached_2mm_and_angles']=sum(r['first_2mm'] is not None for r in rows)
    counts['strict_open_sequence_retained']=sum(r['open_le10pct_before15'] and r['retained_sequence'] and r['native_end_held'] for r in rows)
    dif=abs(command-actual[1:])
    masks=force[1:]<.05
    metrics=dict(closest_mm=describe([r['closest_mm'] for r in rows]),max_command_pct=describe([r['peak_command']*100 for r in rows]),max_measured_pct=describe([r['peak_measured']*100 for r in rows]),free_command_track_mae_pp=float(100*dif[masks].mean()) if masks.any() else None,
        first_grasp_command_pct=describe([100*command[max(r['first_hold']-1,0),r['lane']] for r in at_grasp]),first_grasp_measured_pct=describe([100*r['actual_at_hold'] for r in at_grasp]),first_grasp_displacement_mm=describe([r['first_displacement_mm'] for r in at_grasp if r['first_displacement_mm'] is not None]))
    if 'native_clean' in a:
        counts['training_clean_first']=sum(r.get('training_clean_at_first_hold',False) for r in rows)
        counts['training_clean_first_disagrees']=sum(r.get('training_clean_at_first_hold',False)!=r['clean_first'] for r in rows)
        metrics['cumulative_native_ready']=int(a['native_ready'].sum())
    return dict(seed=seed,N=len(rows),counts=counts,metrics=metrics,rows=rows)

def main():
    report={}
    initial=None
    for case in ('ppo','reference_arm','reference_jaw','reference'):
        file=d/'audit'/(case+'.npz')
        if not file.exists():continue
        a=records(file)
        state=[a[k] for k in ('initial_rgb','initial_q','initial_holder')]+[a['pen'][0]]
        if initial is not None:assert all(np.array_equal(x,y) for x,y in zip(initial,state))
        else:initial=state
        r=measure(237011,a)
        report[case]=r
        if case=='reference':
            old=np.load(d.parent/'pen_xy_research12h_20261122/tolerance_zero_237011.npz')
            r['historical_reference']=dict(peak_tcp_error_mm=float(1000*np.linalg.norm(a['tcp']-old['zero_tcp'],axis=2).max()),held_flags_match=bool(np.array_equal(a['is_grasped'],old['zero_is_grasped'])))
    for f in sorted([*d.glob('pen_redo_grasp*/eval_*.npz'),*d.glob('weights/eval_*.npz')]):
        tag=f.parent.name+'_'+f.stem
        report[tag]=measure(int(f.stem.split('_')[-1]),records(f))
    (d/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    for case,r in report.items():
        print(case, r['counts'],r['metrics'])
if __name__=='__main__':main()
