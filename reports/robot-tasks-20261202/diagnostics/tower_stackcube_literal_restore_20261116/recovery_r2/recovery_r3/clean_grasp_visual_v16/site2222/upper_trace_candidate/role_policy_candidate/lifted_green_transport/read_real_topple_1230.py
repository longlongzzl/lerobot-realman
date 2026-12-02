from pathlib import Path
import json,os,subprocess
art=Path('/data4/py/eval_tower_green_postlift_1230_fixed_2222_20261126/artifacts')
code="""
import hashlib,json,sys
from pathlib import Path
import numpy as np
a=Path(sys.argv[1])
rep=json.loads((a/'REPORT.json').read_bytes())
receipt=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['episodes']==256 and receipt['training_steps']==receipt['optimizer_steps']==0
rows=[]
for sc in rep['scenes']:
    p=a/sc['contact_ledger']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sc['contact_ledger_sha']
    with np.load(p,allow_pickle=False) as z:h=dict(zip(z['fields'].tolist(),np.moveaxis(z['values'],-1,0)))
    for i,n in enumerate(sc['first_ticks']['carried_lower10']):
        if not n:continue
        end=sc['original_episode_end_steps'][i]
        tilt=np.rad2deg(np.arccos(np.clip(h['red_up_z'][:end,i],-1,1)))
        ix=np.flatnonzero(tilt[n-1:]>30)
        if not len(ix):continue
        first=n-1+int(ix[0]);peak=n-1+int(np.argmax(tilt[n-1:]))
        events=[]
        for j in sorted({first-2,first-1,first,first+1,peak,end-1}):
            if j<0 or j>=end:continue
            events.append(dict(t=j+1,red_degrees=float(tilt[j]),lower=float(h['lower_reward'][j,i]),upper=float(h['upper_reward'][j,i]),
                paid=float(h['paid'][j,i]),phase=bool(h['lower_phase_after'][j,i]),upper_role=bool(h['upper_role_before'][j,i]),
                green_red_N=float(h['green_red_N'][j,i]),red_blue_N=float(h['red_blue_N'][j,i]),
                red_xmm=float(1000*h['red_x'][j,i]),red_ymm=float(1000*h['red_y'][j,i])))
        crossed=n-1+ix
        phase_off=h['lower_phase_after'][crossed,i]<.5
        upper_zero=h['upper_reward'][crossed,i]==0
        rows.append(dict(seed=sc['seed'],lane=i,rest=n,ticks_over30=len(ix),phase_off_upper_zero=int((phase_off&upper_zero).sum()),
            green_lift=sc['first_ticks']['carried_green_lift10'][i],events=events))
print(json.dumps(dict(episodes=256,cases=rows)))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,str(art)],capture_output=True,text=True,
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},timeout=60)
if p.returncode:raise RuntimeError(p.stderr[-1500:])
print(p.stdout.strip())
