"""Measure where the current learned policy carries green on independently recorded HOME episodes."""
from pathlib import Path
import json
import os
import subprocess

work=Path('/data4/py/eval_tower_green_postlift_2441_heldout_2222_20261126')
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np

art=Path(sys.argv[1])/'artifacts'
receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0
report=json.loads((art/'REPORT.json').read_bytes())
assert len(report['scenes'])==8
rows=[]
episodes=ordered_grips=ordered_lifts=full=ordered_full=kept=0
for scene in report['scenes']:
    path=art/scene['upper_trace']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene['upper_trace_sha']
    with np.load(path,allow_pickle=False) as z:
        sig=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    first=scene['first_ticks']
    for i,end in enumerate(scene['original_episode_end_steps']):
        episodes+=1
        G=first['carried_green_grasp3'][i]
        L=first['carried_green_lift10'][i]
        timeline=[first[k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10','carried_full20')]
        ordered_grips+=all(timeline[:4]) and timeline[:4]==sorted(timeline[:4])
        ordered=all(timeline[:5]) and timeline[:5]==sorted(timeline[:5])
        ordered_lifts+=ordered
        full+=scene['success_flags'][i]
        ordered_full+=all(timeline) and timeline==sorted(timeline) and scene['success_flags'][i]
        kept+=bool(first['carried_lower10'][i] and scene['physical_quality']['placement_end_flags'][i][0])
        if not ordered:continue
        h={k:v[:end,i] for k,v in sig.items()}
        ticks=np.arange(1,end+1)
        hold=(ticks>=L)&(h['active']>.5)&(h['grip']>.5)&(h['supported']>.5)
        assert hold[L-1]
        xy=h['xy']*1000
        z=h['z']*1000
        dis=np.hypot(xy,z)
        carrying=(ticks>=L)&(h['active']>.5)&(h['grip']>.5)&(h['base_pose']>.5)
        near=carrying&(xy<=20)
        blocked_near=near&(h['supported']<.5)
        closest_physical=int(np.argmin(np.where(carrying,dis,np.inf)))
        physical_target=(h['top_pose']>.5)&(h['base_pose']>.5)&(h['active']>.5)&(ticks>=L)
        best=int(np.argmin(np.where(hold,dis,np.inf)))
        assert abs(float(dis[best])*.001-scene['nearest_held_goal_m'][i])<2e-6
        ix=int(np.argmin(np.where(hold,xy,np.inf)))
        t=L-1
        while t+1<end and hold[t+1]:t+=1
        reason='episode_end' if t==end-1 else ('base_unstable' if h['supported'][t+1]<.5 else ('table_contact' if h['table_contact'][t+1]>.5 else 'grip_lost'))
        rows.append(dict(seed=scene['seed'],lane=i,grip=G,lift=L,best_tick=best+1,
            xy_at_lift_mm=round(float(xy[L-1]),2),xy_best_mm=round(float(xy[ix]),2),z_at_xy_best_mm=round(float(z[ix]),2),
            dist_best_mm=round(float(dis[best]),2),z_at_best_mm=round(float(z[best]),2),xy_at_best_mm=round(float(xy[best]),2),
            max_far_z_mm=float(z[hold&(xy>=20)].max()) if np.any(hold&(xy>=20)) else None,
            max_z_gap_mm=float(z[hold].max()),above_target_away=bool(np.any(hold&(xy>=20)&(z>=0))),
            remaining=end-L, ever_xy10=bool(np.any(hold&(xy<=10))),ever_xy20=bool(np.any(hold&(xy<=20))),
            ever_position_ok=bool(np.any(hold&(xy<=10)&(np.abs(z)<10))),ever_top_pose=bool(np.any(hold&(h['top_pose']>.5))),
            ever_top_load=bool(np.any((ticks>=L)&(h['active']>.5)&(h['top_load']>.5))),
            ever_pose_even_if_gate_off=bool(physical_target.any()),ever_held_xy20_even_if_gate_off=bool(near.any()),
            near_with_gate_off=bool(blocked_near.any()),near_with_finger_on_red=bool((near&(h['red_contact']>.5)).any()),
            best_held_base_geometric_mm=round(float(dis[closest_physical]),2),
            xy_per_final_held_tick_mm=round(float(xy[np.flatnonzero(hold)[-1]]),2),
            held_first_streak=t-L+2,first_streak_exit=reason,held_at_end=bool(hold[-1]),
            first_streak_last_jaw=float(h['jaw'][t]),clip_lane=i==scene['lane']))
assert episodes==256
clip=max(report['scenes'],key=lambda s:tuple(s['clip_criteria']))
summary={k:sum(r[k] for r in rows) for k in ('ever_xy10','ever_xy20','ever_position_ok','ever_top_pose','ever_top_load','held_at_end',
    'ever_pose_even_if_gate_off','ever_held_xy20_even_if_gate_off','near_with_gate_off','near_with_finger_on_red')}
from collections import Counter
summary['first_streak_exit']=dict(Counter(r['first_streak_exit'] for r in rows))
print(json.dumps(dict(episodes=episodes,ordered_grips=ordered_grips,ordered_lifts=ordered_lifts,kept_lower=kept,
    full=full,ordered_full=ordered_full,summary=summary,clip=[clip['seed'],clip['lane']],
    model=report['model'],rows=rows)))
"""
run=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(work)],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=45)
if run.returncode:
    raise RuntimeError(run.stderr[-1500:])
print(run.stdout.strip())
