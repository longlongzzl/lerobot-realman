"""Replay the actual reward tensor implementation on complete archived contacts."""
from pathlib import Path
import base64
import json
import subprocess
import sys
import io
import numpy as np

from analyze import d,measure,records
args=sys.argv[1:] or ['audit/ppo.npz','audit/reference_arm.npz','audit/reference_jaw.npz','audit/reference.npz']
rows={}
for name in args:
    path=d/name
    if not path.is_file(): continue
    a=records(path)
    if 'is_grasped' not in a and path.stem.startswith('tolerance_'):
        prefix=path.stem.split('_')[1]+'_'
        a={k[len(prefix):]:v for k,v in a.items() if k.startswith(prefix)}
    cov=measure(237011,a)['rows']
    def get(k):return a[k]
    row=dict(pose=get('pen'),force=get('robot_pen_force'),held=get('is_grasped').astype(bool),closed=get('gripper_closed_fraction'),dist=get('grasp_target_dist'),down=get('approach_down_score'),perp=get('tcp_jaw_to_pen_perp_score'),collision=(get('finger_table_force')>=.01)|get('arm_touching_table').astype(bool)|get('self_coll').astype(bool))
    row['expected']=np.array([v['clean_first'] for v in cov])
    rows[path.stem]=row
src=(d/'acquisition_reward.py').read_text()
payload={}
for key,r in rows.items():
    buf=io.BytesIO()
    np.savez_compressed(buf,**r)
    payload[key]=base64.b64encode(buf.getvalue()).decode()
src+="""
import base64,io,json,numpy as np
out={}
for tag,blob in payload.items():
    a=np.load(io.BytesIO(base64.b64decode(blob)))
    fields={k:torch.from_numpy(a[k]) for k in a if k!='expected'}
    n=fields['held'].shape[1]
    steps=torch.zeros(n,dtype=torch.int64)
    c=ContactReference(fields['pose'][0],steps)
    for t in range(len(fields['held'])):
        c.observe(step=steps+t,**{k:v[t] for k,v in fields.items()})
    actual=(c.held_seen & c.clean).numpy()
    assert np.array_equal(actual,a['expected']),tag
    out[tag]=dict(n=int(n),matches=int((actual==a['expected']).sum()),clean=int(actual.sum()),any_hold=int(c.held_seen.sum()))
print(json.dumps(out))
"""
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
result=subprocess.run(ssh+['OMP_NUM_THREADS=1 /data4/py/baseline_validation_22/venv/bin/python -B -'],input=('payload='+repr(payload)+'\n'+src).encode(),capture_output=True,check=True)
r=json.loads(result.stdout)
(d/'reward_replay.json').write_text(json.dumps(r,indent=2))
print(r)
