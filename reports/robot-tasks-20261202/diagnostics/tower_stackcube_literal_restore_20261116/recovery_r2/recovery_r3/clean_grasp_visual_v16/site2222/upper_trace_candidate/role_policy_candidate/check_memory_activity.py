import json
import subprocess
import time
from pathlib import Path

base=Path('/data4/py')
work=base/'diag_tower_release_role_memory_1640_2222_20261126'
with (base/'claude_queue/queue.jsonl').open() as stream:
    row=next(r for r in map(json.loads,stream) if r['id']==work.name)
out={k:row.get(k) for k in ('id','status','gpu','started_at','pid','exit_code')}
for k in ('native.log','supervisor.log'):
    path=work/'artifacts'/k
    if path.is_file():
        with path.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-850));out[k]=dict(age=round(time.time()-path.stat().st_mtime),tail=f.read().decode(errors='replace'))
if row.get('status')=='running':
    gpu=str(row['gpu'])
    p=subprocess.run(['nvidia-smi','--id='+gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
    out['used_mib_util_pct']=p.stdout.strip()
print(json.dumps(out))
