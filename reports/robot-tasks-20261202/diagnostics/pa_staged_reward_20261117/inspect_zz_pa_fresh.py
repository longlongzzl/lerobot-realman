import json,subprocess
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl')
for d in ['out','code','assets','envs','']:
 print(d,[x.name for x in (B/d).iterdir() if d!='out' or any(s in x.name.lower() for s in ['pa_','pick_any','pickanything','visdex','dispatcher'])][:150])
q=B/'out/dispatcher_ops16/queue.jsonl'
rows=list(map(json.loads,q.read_bytes().splitlines()))
for j in [x for x in rows if x.get('status') in ['running','queued']][-15:]:print(j['id'],j['status'],j.get('allowed_gpus'))
print(subprocess.run(['find',str(B/'assets'),'-maxdepth','6','-iname','*visdex*'],stdout=subprocess.PIPE).stdout.decode()[:1200])
