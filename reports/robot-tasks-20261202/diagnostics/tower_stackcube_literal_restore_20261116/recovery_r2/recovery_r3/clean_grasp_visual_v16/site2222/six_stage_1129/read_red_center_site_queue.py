from collections import Counter
import json
from pathlib import Path
import subprocess

roots = [Path('/myhome/lpy/claude_exp_7001/claude_queue'), Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')]
q = next(p for p in roots if (p/'queue.jsonl').is_file())
rows = [json.loads(line) for line in (q/'queue.jsonl').read_bytes().splitlines() if line.strip()]
gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().splitlines()
def visible(r):
    return {k:r.get(k) for k in ('id','status','priority','allowed_gpus','gpu','training_steps','reward_version','hold_reason')}
print(json.dumps(dict(queue=str(q), counts=dict(Counter(r.get('status') for r in rows)), gpu=gpu,
                      version_rows=[visible(r) for r in rows if 'tower_red_center_distance' in r.get('id','')],
                      waiting=sum(r.get('status')=='queued' and r.get('priority',90)<=90 for r in rows))))
