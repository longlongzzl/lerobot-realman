from pathlib import Path
import json,sys,subprocess
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));print(d.serial_ready(rows),d.storage_ok(),sum(x['status']=='queued' for x in rows));print(subprocess.getoutput('nvidia-smi --query-gpu=index,memory.free --format=csv,noheader'))
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1')
x=next(x for x in rows if x['id']==w.name);print({k:x.get(k) for k in ['command','env','kind','peak_mib','allowed_gpus']})

