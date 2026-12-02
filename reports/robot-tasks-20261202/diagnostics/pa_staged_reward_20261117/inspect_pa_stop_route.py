from pathlib import Path
import json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16'); W=Q.parent/'pa_grasp_fresh50m_zz_20261126_r1'
j=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==W.name)
print({k:v for k,v in j.items() if k in ('command','pid','worker_pid','status','supervisor_pid','workdir','lease','guard_retry','automatic_retry')})
for p in [Q/'unified_dispatcher.py', Q/'queue_worker.py',W/'train.py']+list(Q.glob('*guard*.py'))[:4]:
 if p.exists():
  for i,l in enumerate(p.read_text().splitlines()):
   if 'stop_request' in l or 'SIGTERM' in l or 'cancel' in l.lower() and 'status' in l:print(p.name,i,l[:200])
print([p.name for p in Q.iterdir() if p.suffix=='.py' and any(k in p.name for k in ['stop','worker','guard'])][:40])
