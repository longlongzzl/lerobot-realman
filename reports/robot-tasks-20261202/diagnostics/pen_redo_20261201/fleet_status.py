from pathlib import Path
import subprocess,json,os
p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=20)
base=Path('/data4/py')
print(json.dumps(dict(devices=[list(map(int,line.split(','))) for line in p.stdout.splitlines() if line.strip()],runtime_mounted=(base/'pen_native_runtime_20261114_r1/original').is_dir(),checkpoint_mounted=(base/'pen_oracle_ppo_20261129_r1/artifacts/latest.pt').is_file(),queue=(base/'claude_queue/ops14c_dispatcher.py').exists())))
