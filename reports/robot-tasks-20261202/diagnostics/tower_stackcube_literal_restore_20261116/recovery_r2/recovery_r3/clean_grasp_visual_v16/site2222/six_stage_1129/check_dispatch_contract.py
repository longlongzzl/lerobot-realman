from pathlib import Path
import json
p=Path('/data4/py/claude_queue/ops14c_dispatcher.py')
lines=p.read_text().splitlines()
keys=('require_empty_gpu','preferred_gpu','allowed_gpus','all_idle','only_empty','minimum_gap','priority','gpu_used >','memory_used','empty_only')
out={i+1:lines[max(0,i-2):i+4] for i,l in enumerate(lines) if any(k in l for k in keys) and len(l)<1200}
print(json.dumps(out))
