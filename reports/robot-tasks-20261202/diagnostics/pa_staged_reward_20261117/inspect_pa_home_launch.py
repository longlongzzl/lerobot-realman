from pathlib import Path
import json,subprocess
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
print(json.dumps(dict(gpus=subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader'),apps=subprocess.getoutput('nvidia-smi --query-compute-apps=gpu_uuid,process_name,used_memory --format=csv,noheader'),budget=json.loads((w/'BUDGET.json').read_text()),assets={p.name:[l for l in p.read_text(errors='ignore').splitlines() if 'visdex' in l.lower() and ('mesh' in l or 'path' in l or 'scale' in l)][:20] for p in (w/'runtime').rglob('*.py') if 'parent' in p.name or p.name=='asset_cache.py'})))
