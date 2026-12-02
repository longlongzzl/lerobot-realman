"""Compare a ten-control handoff from the existing actor phase bit with the contact-qualified physical reference."""
from pathlib import Path
import os
import json
import subprocess

base=Path('/data4/py')
jobs=['diag_tower_stage_matched_role_inputs_1640_2222_20261126','diag_tower_own_home_roles_1640_2222_20261126']
code=r"""
import hashlib,json,sys
import numpy as np
from pathlib import Path
out={}
for path in sys.argv[1:]:
    art=Path(path)/'artifacts'
    report=json.loads((art/'REPORT.json').read_bytes())
    groups={}
    for s in report['scenes']:
        if s['mode'] not in ('new_upper','roles_lower_phase'):continue
        src=art/s['role_trace']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==s['role_sha']
        with np.load(src,allow_pickle=False) as z:
            h=z['values'];f=z['fields'].tolist()
        assert h.shape[:2]==(300,32)
        phase=h[:,:,f.index('phase_orig')]>.5
        physical=h[:,:,f.index('after')]>.5
        run=np.zeros(32,int)
        latched=np.zeros(32,bool)
        at=np.zeros(32,int)
        ref=np.zeros(32,int)
        disagree=np.zeros(32,int)
        for t in range(300):
            # Phase on entry to this control describes the preceding physics step.
            # HOME observation is excluded from the consecutive post-control count.
            if t:
                run=np.where(phase[t],run+1,0);latched|=run>=10
            live=t<np.array([r['end'] for r in s['rows']])
            at=np.where(live & latched & (at==0),t+1,at)
            ref=np.where(live & physical[t] & (ref==0),t+1,ref)
            disagree+=live & (latched!=physical[t])
        record=groups.setdefault(s['mode'],[])
        for i,(a,b,d) in enumerate(zip(at,ref,disagree)):
            record.append(dict(seed=s['seed'],i=i,public=int(a),physical=int(b),delta_controls=int(d),
                green_first=s['rows'][i]['first']['grip3'],lift=s['rows'][i]['first']['lift10']))
    out[art.parent.name]={m:dict(episodes=len(rr),same=sum(r['delta_controls']==0 for r in rr),
        both=sum(bool(r['public'] and r['physical']) for r in rr),only_public=sum(bool(r['public'] and not r['physical']) for r in rr),
        only_reference=sum(bool(r['physical'] and not r['public']) for r in rr),mismatches=[r for r in rr if r['delta_controls']]) for m,rr in groups.items()}
print(json.dumps(out))
"""
p=subprocess.run(['nice','-n','15','/data4/py/baseline_validation_22/venv/bin/python','-B','-c',code,*[str(base/j) for j in jobs]],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
if p.returncode:raise RuntimeError(p.stderr[-1500:])
print(p.stdout.strip())
