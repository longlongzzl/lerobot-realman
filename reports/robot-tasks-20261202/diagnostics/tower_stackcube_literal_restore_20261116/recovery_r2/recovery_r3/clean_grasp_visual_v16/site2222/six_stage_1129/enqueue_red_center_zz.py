"""Submit one v5 row through the ZZ queue's locked append interface."""
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

job='ours_tower_red_center_distance_s1_zz_20261202_r1'
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
w=q.parent/job
sys.path.insert(0,str(q))
import unified_dispatcher as dispatcher

def read(name):
    return json.loads((w/name).read_bytes())
row=read('row.json')
spec=read('LONG_SPEC.json')
proof=read('CPU_READY.json')
assert spec['id']==row['id']==job and row['workdir']==str(w)
assert spec['reward_version']==row['reward_version']=='tower_six_stage_red_center_distance_v5'
assert proof['red_distance']['passed'] and proof['ppo_numerics']['passed'] and proof['six_stage']['passed']
init=proof['initial']['fresh_initializer']
assert init['model_step']==init['optimizer_steps']==0 and init['parent_checkpoint'] is None
assert row['status']=='queued' and row['priority']==90 and row['training_steps']==29995008 and row['require_empty_gpu'] is False
assert not dispatcher.allocator_requires_empty_gpu(row) and dispatcher.verified(row)
assert spec['dispatcher_sha256']==hashlib.sha256((q/'unified_dispatcher.py').read_bytes()).hexdigest()
queue=q/'queue.jsonl'
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    data=queue.read_bytes()
    rows=list(map(json.loads,data.splitlines()))
    if not any(item['id']==job for item in rows):
        assert not (w/'GUARD_CLAIM.json').exists() and not (q/(job+'.launch.json')).exists()
        assert data.endswith(b'\n')
        target=q/(job+'.incoming')
        target.write_bytes(data+json.dumps(row).encode()+b'\n')
        os.replace(target,queue)
    saved,=[r for r in map(json.loads,queue.read_bytes().splitlines()) if r['id']==job]
print(json.dumps({k:saved.get(k) for k in ('id','status','priority','gpu','allowed_gpus','require_empty_gpu','training_steps','reward_version','parent_checkpoint')}))
