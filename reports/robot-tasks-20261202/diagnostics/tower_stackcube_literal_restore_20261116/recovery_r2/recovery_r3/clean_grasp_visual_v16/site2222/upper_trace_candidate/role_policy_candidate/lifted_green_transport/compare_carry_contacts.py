"""Count observed green/red contacts in matched fixed HOME evaluations; one row per actual lift."""
import json,os,subprocess
from pathlib import Path

root=Path('/data4/py')
jobs=['eval_tower_green_postlift_0820_fixed_2222_20261126']+[
    'eval_tower_ref_roles_%04d_fixed_2222_20261126'%i for i in (1640,2050,2441)]
code="""
import sys,json,hashlib
import numpy as np
from pathlib import Path
from collections import Counter
out={}
for folder in sys.argv[1:]:
    w=Path(folder);art=w/'artifacts'
    receipt=json.loads((art/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['episodes']==256 and receipt['training_steps']==receipt['optimizer_steps']==0
    rep=json.loads((art/'REPORT.json').read_bytes())
    assert len(rep['scenes'])==8
    rs=[]
    for s in rep['scenes']:
        if 'upper_trace' not in s:break
        p=art/s['upper_trace'];assert hashlib.sha256(p.read_bytes()).hexdigest()==s['upper_trace_sha']
        with np.load(p,allow_pickle=False) as z:h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
        f=s['first_ticks']
        for i in range(32):
            times=[f[k][i] for k in ('red_grasp3','red_lift10','carried_lower10','carried_green_grasp3','carried_green_lift10')]
            if not all(times) or times!=sorted(times):continue
            sl=slice(times[-1]-1,s['original_episode_end_steps'][i])
            v={k:x[sl,i] for k,x in h.items()}
            holding=(v['active']>.5)&(v['grip']>.5)
            base=v['base_pose']>.5
            assert holding[0] and v['supported'][0]>.5
            # Distinguish contact by a held green block outside the placement column
            # from intended vertical settling during release and later table collisions.
            contact=holding&base&(v['top_load']>.5)
            low_side=contact&(v['xy']>.020)&(v['z']<0)
            disturbed=v['supported']<.5
            j=np.flatnonzero(low_side)
            loss=np.flatnonzero(disturbed)
            near_loss=False
            if len(loss):near_loss=bool(low_side[max(0,loss[0]-3):loss[0]+4].any())
            initial=True
            stop=len(holding)
            for step in range(len(holding)):
                if not holding[step] or disturbed[step]:
                    stop=step;break
            assert stop>0
            far_clear=(v['xy'][:stop]>=.020)&(v['z'][:stop]>=0)
            rs.append(dict(seed=s['seed'],lane=i,contact=bool(contact.any()),low_side=bool(len(j)),
                clear_before_first_break=bool(far_clear.any()),first_break_with_low_side=near_loss,
                lower_lost_during_first_hold=bool(stop<len(holding) and disturbed[stop]),
                any_position_close_during_first_hold=bool((v['xy'][:stop]<=.020).any()),
                any_below_50mm_during_first_hold=bool((v['xy'][:stop]<=.05).any()),
                contact_tick=times[-1]+int(j[0]) if len(j) else None,loss_tick=times[-1]+int(loss[0]) if len(loss) else None))
    else:
        cats=['contact','low_side','clear_before_first_break','first_break_with_low_side','lower_lost_during_first_hold',
              'any_position_close_during_first_hold','any_below_50mm_during_first_hold']
        out[w.name]=dict(episodes=256,ordered=len(rs),summary={k:sum(r[k] for r in rs) for k in cats},rows=rs)
        continue
    out[w.name]=dict(no_upper_trace=True)
print(json.dumps(out))
"""
out=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,*[str(root/j) for j in jobs]],capture_output=True,text=True,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=50)
if out.returncode:raise RuntimeError(out.stderr[-1600:])
print(out.stdout.strip())
