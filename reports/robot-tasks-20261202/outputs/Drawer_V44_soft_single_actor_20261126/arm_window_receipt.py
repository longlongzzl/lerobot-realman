"""Report both measured 120-control windows of a completed 240-control evaluation."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

local=Path(__file__).resolve().parent
sys.path.insert(0,str(local.parents[1]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run_python

job='drawer_v44_soft_arm_envelope_20261127_r1'
d=local/job
assert (d/'COMPLETED.json').is_file()
original=(d/'health.jsonl').read_bytes()
episodes=[json.loads(line) for line in original.splitlines()]
if len(episodes)==4:
    assert all(e['last_control']-e['first_control']==119 for e in episodes)
    sys.exit(0)
assert len(episodes)==2 and sum(e['scene_transitions'] for e in episodes)==15360
windows=[]
for e in episodes:
    path=d/e['source']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==e['source_hash']
    with np.load(path) as z:
        assert z['q'].shape==(240,32,7)
        for start,stop in ((0,120),(120,240)):
            q=z['q'][start:stop];target=z['target'][start:stop]
            assert np.isfinite(q).all() and np.isfinite(target).all()
            delta=.05*z['action'][start:stop,:,:7].clip(-1,1)
            prev=z['initial_target'] if not start else z['target'][start-1]
            np.testing.assert_allclose(target,prev[None]+delta.cumsum(0),rtol=0,atol=.0001)
            windows.append(dict(e,kind='verified recorded evaluation window',first_control=start+1,last_control=stop,
                                scene_transitions=(stop-start)*32,max_joint_tracking_error_rad=float(abs(q-target).max())))
assert sum(e['scene_transitions'] for e in windows)==sum(e['scene_transitions'] for e in episodes)
body=''.join(json.dumps(r)+'\n' for r in windows).encode()
script="""from pathlib import Path
import os,hashlib
p=Path('/data-training/zz/claude_robot_rl/out')/job
assert (p/'COMPLETED.json').is_file()
h=p/'health.jsonl'; assert h.read_bytes()==original
for name,digest in sources.items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest
backup=p/'health_by_episode.jsonl'
if not backup.exists():backup.write_bytes(original)
assert backup.read_bytes()==original
tmp=p/'health_by_window.tmp'
with tmp.open('xb') as f:f.write(body);f.flush();os.fsync(f.fileno())
os.replace(tmp,h);print('Verified four recorded windows, 15360 existing transitions in total')
"""
prefix='job='+repr(job)+'\noriginal='+repr(original)+'\nbody='+repr(body)+'\nsources='+repr({e['source']:e['source_hash'] for e in episodes})+'\n'
r=run_python('zz-drawer',(prefix+script).encode());print(r.stdout.decode(),r.stderr.decode());r.check_returncode()
