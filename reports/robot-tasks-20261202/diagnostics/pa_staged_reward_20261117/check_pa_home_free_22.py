import subprocess,json
from pathlib import Path
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
rows=list(map(json.loads,(q/'queue.jsonl').read_text().splitlines()))
print(json.dumps(dict(active=[(j['id'],j.get('gpu')) for j in rows if j['status']=='running'],apps=subprocess.getoutput('nvidia-smi --query-compute-apps=gpu_uuid,used_memory --format=csv,noheader'))))
