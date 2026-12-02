"""Measure horizontal travel and release on complete, recorded upper grasps of the deployed role policy."""
from pathlib import Path
import json
import os
import subprocess

base=Path('/data4/py')
names=['diag_tower_release_role_policy_1640_2222_20261126','diag_tower_release_role_unseen_1640_2222_20261126']
code=r"""
import hashlib,json,sys
import numpy as np
from pathlib import Path
out={}
for work in map(Path,sys.argv[1:]):
    art=work/'artifacts'
    if not (art/'TEARDOWN_READY.json').is_file():continue
    rep=json.loads((art/'REPORT.json').read_bytes())
    assert rep['model']==rep['donor_model'] and rep['train_steps']==rep['optimizer_updates']==0
    rows=[]
    for s in rep['scenes']:
        if s['mode']!='release_roles':continue
        geo=art/s['geometry'];act=art/s['role_trace']
        assert hashlib.sha256(geo.read_bytes()).hexdigest()==s['geometry_sha'] and hashlib.sha256(act.read_bytes()).hexdigest()==s['role_sha']
        with np.load(geo,allow_pickle=False) as z:g=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        with np.load(act,allow_pickle=False) as z:a=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        for i,r in enumerate(s['rows']):
            if not r['first']['grip3']:continue
            h={k:v[:,i] for k,v in g.items()}
            t=(r['first']['lift10'] or r['first']['grip3'])-1
            mask=(h['active']>.5)&(h['supported']>.5)&(h['clean_green']>.5)
            assert mask[t]
            end=t
            while end<299 and mask[end+1]:end+=1
            xy=h['target_xy']*1000;z=h['target_z']*1000;sl=slice(t,end+1)
            idx=t+int(np.argmin(xy[sl]))
            cause='episode_end' if end==299 else ('lower_lost' if h['supported'][end+1]<.5 else ('table_contact' if h['finger_table'][end+1]>.5 else 'grip_lost'))
            # Errors describe the actual green center relative to its required placement center.
            rows.append(dict(seed=s['seed'],lane=i,stable_lift10=bool(r['first']['lift10']),start=t+1,end=end+1,
                held_after_qualification=end-t+1,exit=cause,xy_start_mm=round(float(xy[t]),2),xy_best_mm=round(float(xy[idx]),2),
                xy_end_mm=round(float(xy[end]),2),horizontal_improvement_mm=round(float(xy[t]-xy[idx]),2),
                z_gap_at_best_mm=round(float(z[idx]),2),green_bottom_peak_mm=round(float(1000*h['green_bottom'][sl].max()),2),
                jaw_last=float(a['jaw_after'][end,i]),base_released_end=r['end_base'],full=r['success']))
    out[work.name]=rows
print(json.dumps(out))
"""
p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,*[str(base/n) for n in names]],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=70)
if p.returncode:raise RuntimeError(p.stderr[-1500:])
print(p.stdout.strip())
