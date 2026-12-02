import json,sys,time
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(q))
import unified_dispatcher as d
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
serial=json.loads((q/'serial_start.json').read_bytes())
h=Path(serial['workdir'])/'health.jsonl'
idle=json.loads((q/'idle_samples.json').read_bytes()).get('6',[])
with (q/'events.jsonl').open('rb') as f:
    f.seek(0,2);f.seek(max(0,f.tell()-120000))
    logs=[]
    for line in f.read().splitlines()[-28:]:
        try:v=json.loads(line)
        except ValueError:continue
        logs.append({k:(str(val)[:510] if k=='reasons' else val) for k,val in v.items() if k in ('event','kind','id','error','reason','reasons','passed','timestamp')})
print(json.dumps(dict(now=time.time(),serial_ready=d.serial_ready(rows),serial=serial,prior_health=h.exists(),storage=d.storage_ok(),
   samples=len(idle),span=(idle[-1]['time']-idle[0]['time']) if idle else 0,
   events=[(p.name,p.stat().st_size) for p in q.iterdir() if p.name in ('events.jsonl','dispatcher.log','daemon.log','dispatch_events.jsonl')],
   has_root_health=(q.parent/'ours_tower_red_center_distance_s1_zz_20261202_r1'/'health.jsonl').exists(),
   recent=logs,last_admission=json.loads((q/'host_admission.json').read_bytes()).get('id'))))
