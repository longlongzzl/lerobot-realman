"""Ask the canonical idle dispatcher for one normal scheduling cycle."""
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

q = Path('/myhome/lpy/claude_exp_7001/claude_queue')
program = q / 'unified_dispatcher.py'
rows = [json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines() if l.strip()]
job = next(job for job in ('ours_tower_red_center_distance_s1_7001_20261201_r2','ours_tower_red_center_distance_s1_7001_20261201_r1') if any(r['id']==job for r in rows))
row, = [r for r in rows if r['id']==job]
spec = json.loads((Path(row['workdir'])/'LONG_SPEC.json').read_bytes())
assert spec['id']==job and spec['reward_version']=='tower_six_stage_red_center_distance_v5'
assert hashlib.sha256(program.read_bytes()).hexdigest()==spec['dispatcher_sha256']
assert row['priority']==90 and row['require_empty_gpu'] and row['allowed_gpus'] in ([2],[3])
if row['status']=='queued' or (row['status']=='running' and (q/(job+'.result.json')).exists()):
    assert all(r['id']==job for r in rows if r['status']=='queued')
    with (q/'dispatcher.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(id=job, dispatcher='live')))
            sys.exit(0)
    with (q/'dispatcher.log').open('ab') as log:
        p = subprocess.run([row['command'][0],'-B','-u',str(program),'--once'],cwd=str(q),
                           stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=60)
    if p.returncode:
        raise RuntimeError(('dispatch cycle exited', p.returncode))
rows = [json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines() if l.strip()]
row, = [r for r in rows if r['id']==job]
print(json.dumps({k:row.get(k) for k in ('id','status','gpu','priority','exit_code')}))
