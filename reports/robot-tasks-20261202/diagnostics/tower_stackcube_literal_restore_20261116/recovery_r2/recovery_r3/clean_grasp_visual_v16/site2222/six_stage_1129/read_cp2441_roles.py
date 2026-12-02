import subprocess,os
code = """
import json,numpy as np,hashlib
from pathlib import Path
out={}
for dataset in ['fixed','heldout']:
    path=Path('/data4/py/eval_tower_red_topple_2441_'+dataset+'_2222_20261127/artifacts')
    r=json.loads((path/'REPORT.json').read_bytes())
    assert r['model']=='90d9fe4b7552ae90589568c872735a38986755c5c435ec69f80f4ccc541947f2'
    totals=dict(episodes=0,stable10=0,role_seen_by_actor=0,ordered_lower10=0,ordered_switched=0,on_last_tick=0)
    delay=[]
    for s in r['scenes']:
        ledger=path/s['contact_ledger']
        assert hashlib.sha256(ledger.read_bytes()).hexdigest()==s['contact_ledger_sha']
        with np.load(ledger,allow_pickle=False) as f:
            c=dict(zip(f['fields'].tolist(),np.moveaxis(f['values'],-1,0)))
        for i,end in enumerate(s['original_episode_end_steps']):
            phase=c['lower_phase_after'][:end,i]>.5
            role=c['upper_role_before'][:end,i]>.5
            stable=np.where(np.convolve(phase.astype(int),np.ones(10,dtype=int),'valid')==10)[0]+9 if end>=10 else []
            ordered=[s['first_ticks'][k][i] for k in ('red_grasp3','red_lift10','carried_lower10')]
            ordered=0<ordered[0]<=ordered[1]<=ordered[2]
            totals['episodes']+=1;totals['stable10']+=int(len(stable)>0);totals['role_seen_by_actor']+=int(role.any())
            totals['ordered_lower10']+=int(ordered);totals['ordered_switched']+=int(ordered and role.any())
            if len(stable):
                assert role.any() or stable[0]==end-1
                if role.any():delay.append(int(np.where(role)[0][0]-stable[0]))
                else:totals['on_last_tick']+=1
    out[dataset]=dict(**totals,delay_ticks=sorted(set(delay)))
print(json.dumps(out))
"""
p=subprocess.run(['/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
if p.returncode:raise ValueError(p.stderr)
print(p.stdout.strip())

