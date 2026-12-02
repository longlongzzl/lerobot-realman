from pathlib import Path
import json
import subprocess
q=Path('/data4/py/claude_queue')
rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines()]
job=next(r for r in rows if r['id']=='ours_tower_green_postlift_red_topple_s1_2222_20261127_r1')
keys=('id','status','gpu','preferred_gpu','allowed_gpus','priority','hold_reason','started_at','exit_code','outcome','last_error','pid')
n=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
print(json.dumps(dict(job={k:job.get(k) for k in keys},gpus=n.stdout.splitlines(),running=[(r['id'],r.get('gpu')) for r in rows if r.get('status')=='running'],queued=[(r['id'],r.get('priority')) for r in rows if r.get('status')=='queued'][-12:])))
