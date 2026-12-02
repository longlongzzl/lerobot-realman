from pathlib import Path
import json,subprocess
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
rows=[json.loads(x) for x in (q/'queue.jsonl').read_text().splitlines()]
print(json.dumps(dict(jobs=[{k:j.get(k) for k in ['id','status','reason','gpu','priority','peak_mib']} for j in rows if j['status'] in ['running','queued']],gpus=subprocess.getoutput('nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader'),dispatcher_source=(q/'unified_dispatcher.py').read_text()[-14000:])))
