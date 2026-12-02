"""Compare real lower and upper carry heights inside the same episodes with both ordered lifts."""
from pathlib import Path
import os
import subprocess

work=Path('/data4/py/eval_tower_ref_roles_1640_fixed_2222_20261126')
code="""
from pathlib import Path
import hashlib,json,sys
import numpy as np
art=Path(sys.argv[1])/'artifacts'
report=json.loads((art/'REPORT.json').read_bytes())
assert (art/'EVALUATION_RECEIPT.json').is_file()
def traces(scene,name,checksum):
    path=art/scene[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==scene[checksum]
    with np.load(path,allow_pickle=False) as z:return dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
rows=[]
for s in report['scenes']:
    g=traces(s,'upper_trace','upper_trace_sha');a=traces(s,'release_trace','release_trace_sha')
    for i in range(32):
        f=[s['first_ticks'][k][i] for k in ['red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10']]
        if not all(f) or f!=sorted(f): continue
        target={}
        for label,signals,begin,end,xykey,zkey in [('red',a,f[1],f[2],'xy_error','z_error'),('green',g,f[4],s['original_episode_end_steps'][i],'xy','z')]:
            # Row zero of both files corresponds to the state after control one.
            live=signals['active'][:,i]>.5
            time=np.arange(1,len(live)+1)
            hold=(signals['held_before'][:,i]>.5) if label=='red' else ((signals['grip'][:,i]>.5)&(signals['supported'][:,i]>.5))
            xy=signals[xykey][:,i]*1000;z=signals[zkey][:,i]*1000
            mask=live&hold&(time>=begin)&(time<=end)
            transit=mask&(xy>20)
            above=transit&(z>=0)
            target[label]=dict(remaining=300-begin,held_controls=int(mask.sum()),away_controls=int(transit.sum()),
                peak_z_above_goal_mm=float(z[transit].max()) if transit.any() else None,
                best_xy_while_above_goal_mm=float(xy[above].min()) if above.any() else None,
                reached_height=bool(above.any()),exceeded_by_12mm=bool((transit&(z>=12)).any()),
                entered_xy20=bool((mask&(xy<=20)).any()))
        rows.append(dict(seed=s['seed'],lane=i,**target))
def stats(k):
    a=[r[k] for r in rows]
    peaks=[y['peak_z_above_goal_mm'] for y in a if y['peak_z_above_goal_mm'] is not None]
    return dict(episodes=len(a),away20=sum(y['away_controls']>0 for y in a),
        reached_height=sum(y['reached_height'] for y in a),exceeded_by_12mm=sum(y['exceeded_by_12mm'] for y in a),
        entered_xy20=sum(y['entered_xy20'] for y in a),peak_height_quantiles_mm=np.quantile(peaks,[0,.25,.5,.75,1]).tolist(),
        at_least_120_controls_left=sum(y['remaining']>=120 for y in a))
print(json.dumps(dict(red=stats('red'),green=stats('green'),rows=rows)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(work)],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=55)
if p.returncode:
    raise RuntimeError(p.stderr[-1300:])
print(p.stdout.strip())
