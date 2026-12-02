from pathlib import Path
import json
import subprocess

base=Path('/data4/py')
rows=[json.loads(x) for x in (base/'claude_queue/queue.jsonl').read_bytes().splitlines() if x.strip()]
def smi(columns):
    result=subprocess.run(['nvidia-smi',*columns,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15,check=True)
    return [s.strip().split(', ') for s in result.stdout.splitlines() if s.strip()]
gpus=smi(['--query-gpu=index,uuid,memory.used,utilization.gpu'])
procs=smi(['--query-compute-apps=gpu_uuid,pid'])
states=[]
for gid,uuid,mib,pct in gpus:
    if int(gid) not in (1,3,4,5,6,7): continue
    states.append(dict(gpu=int(gid),used_mib=int(mib),util=int(pct),processes=sum(u==uuid for u,_ in procs),
                       running_queue_rows=sum(r.get('status')=='running' and r.get('gpu')==int(gid) for r in rows)))
print(json.dumps(states))
