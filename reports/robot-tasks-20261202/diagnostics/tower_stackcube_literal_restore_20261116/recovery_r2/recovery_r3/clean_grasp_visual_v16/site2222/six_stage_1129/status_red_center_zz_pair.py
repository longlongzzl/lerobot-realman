import json
from pathlib import Path
import time
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
job='ours_tower_red_center_distance_s1_zz_20261202_r1'
w=q.parent/job
n=w/'artifacts/native'
def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
def last(p):
    if p.is_file():
        with p.open('rb') as f:
            f.seek(0,2)
            f.seek(max(0,f.tell()-16000))
            for l in reversed(f.read().splitlines()):
                try:return json.loads(l)
                except ValueError:continue
    return {}
r=next(r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r['id']==job)
out={k:r.get(k) for k in ('id','status','gpu','priority','a6_card_class','peak_mib','shared_with','reason')}
guard=read(w/'GUARD_CLAIM.json')
h=last(n/'health.jsonl')
gate=read(n/'NATIVE_REWARD_GATE.json')
root_health=w/'health.jsonl'
recent=[json.loads(line).get('healthy') for line in root_health.read_bytes().splitlines()[-3:]] if root_health.is_file() else []
out.update(result=read(q/(job+'.result.json')),guard=guard,pid_alive=bool(guard and Path('/proc',str(guard['pid'])).exists()),
           steps=h.get('model_step'),updates=h.get('Adam_returned'),actual_reward=gate.get('reward_version'),
           max_supervised_per_gpu=read(q/'config.json')['max_jobs_per_gpu'], recent_healthy=recent)
if not h:
    log=w/'artifacts/native.log'
    if log.is_file():
        with log.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-1000));out['log']=f.read().decode(errors='replace')
    out['serial']=read(q/'serial_start.json')
    out['pause']=read(q/'NEEDS_MAIN.json')
print(json.dumps(out))
