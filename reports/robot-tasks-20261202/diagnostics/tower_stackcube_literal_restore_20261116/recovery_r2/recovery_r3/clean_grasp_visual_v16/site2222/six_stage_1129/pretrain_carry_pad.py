from pathlib import Path
import json,hashlib,subprocess
d=Path('/data4/py/codex_tower_carry_pad_target_s1_2222_20261201_r1')
s,r=[json.loads((d/n).read_bytes()) for n in ('LONG_SPEC.json','row.json')]
print(json.dumps(dict(id=r['id'],goal=r['training_steps'],gpus=r['allowed_gpus'],pins={k:[v,hashlib.sha256((d/k).read_bytes()).hexdigest()] for k,v in s['policy_source'].items() if hashlib.sha256((d/k).read_bytes()).hexdigest()!=v},gpu_state=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),queued=any(x['id']==r['id'] for x in map(json.loads,(d.parent/'claude_queue/queue.jsonl').read_bytes().splitlines())))))
