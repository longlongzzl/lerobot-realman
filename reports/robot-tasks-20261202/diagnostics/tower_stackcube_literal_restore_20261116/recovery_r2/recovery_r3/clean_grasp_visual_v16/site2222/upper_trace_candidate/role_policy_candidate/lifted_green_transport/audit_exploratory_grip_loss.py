"""Measure jaw requests and real block motion immediately before loss of a stable green grip."""
from pathlib import Path
import os,subprocess

code = """
from pathlib import Path
import hashlib,json
import numpy as np

art=Path('/data4/py/diag_tower_sample_upper_1640_2222_20261126/artifacts')
rep=json.loads((art/'REPORT.json').read_bytes())
rows=[]
for s in rep['scenes']:
    f=art/s['trace']; assert hashlib.sha256(f.read_bytes()).hexdigest()==s['sha']
    with np.load(f,allow_pickle=False) as z:
        h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    for i,timeline in enumerate(s['first']):
        stamps=timeline[:5]
        if min(stamps)<=0 or sorted(stamps)!=stamps:continue
        L=stamps[4]-1
        t=L+1
        end=s['end'][i]
        live=h['active'][:end,i]>.5
        held=live & (h['green_grip'][:end,i]>.5)&(h['lower'][:end,i]>.5)
        assert held[L]
        while t<end and held[t]:t+=1
        if t==end:
            why='end'
        elif h['lower'][t,i]<.5:
            why='base'
        else:
            why='lost_grip'
        # All these commands were issued from a physically supported, gripped state.
        last=min(t,end-1)
        actions=h['sampled_jaw'][L+1:last+1,i]
        means=h['mean_jaw'][L+1:last+1,i]
        length=last-L
        if length:
            delta=(h['xy'][last,i]-h['xy'][L,i])*1000
            zdelta=(h['z'][last,i]-h['z'][L,i])*1000
        else:delta=zdelta=0
        rows.append(dict(seed=s['seed'],lane=i,lift=stamps[4],why=why,first_duration=t-L,
                         remaining=end-L-1,xydelta_mm=float(delta),zdelta_mm=float(zdelta),
                         med_mean=float(np.median(means)) if length else None,
                         negative_commands=int((actions<0).sum()),commands=len(actions),
                         min_last_3=float(np.min(actions[-3:])) if length else None,
                         jaw_at_exit=float(actions[-1]) if length else None))
lost=[x for x in rows if x['why']=='lost_grip']
print(json.dumps(dict(n=len(rows),by_exit={k:sum(x['why']==k for x in rows) for k in ('end','base','lost_grip')},
    median_first_duration=float(np.median([x['first_duration'] for x in rows])),negative_commands=sum(x['negative_commands'] for x in rows),
    commands=sum(x['commands'] for x in rows),lost_negative_last3=sum(x['min_last_3']<0 for x in lost),
    lost_closing_half_at_exit=sum(x['jaw_at_exit']>=0 for x in lost),horizontal_improved=sum(x['xydelta_mm']<0 for x in rows),
    median_xy_change_mm=float(np.median([x['xydelta_mm'] for x in rows])),median_z_change_mm=float(np.median([x['zdelta_mm'] for x in rows])),
    rows=rows)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],capture_output=True,text=True,
    timeout=90,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
if p.returncode:raise RuntimeError(p.stderr[-1800:])
print(p.stdout.strip())
