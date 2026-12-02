from pathlib import Path
import subprocess,json
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
o=w.parent/'pa_video_export_20261201';o.mkdir(exist_ok=True)
code="""import torch,json,hashlib,sys
from pathlib import Path
w=Path(sys.argv[1]);o=Path(sys.argv[2])
c=torch.load(w/'artifacts/latest.pt',map_location='cpu',weights_only=False)
keys=['model','model_digest','iteration','training_completed']
torch.save({k:c[k] for k in keys},o/'source.pt')
print(json.dumps(dict(path=str(o/'source.pt'),steps=c['training_completed'],iteration=c['iteration'],sha256=hashlib.sha256((o/'source.pt').read_bytes()).hexdigest())))
"""
p=subprocess.run(['/data-training/zz/claude_robot_rl/envs/maniskill3/bin/python','-Bc',code,str(w),str(o)],capture_output=True,text=True,check=True)
print(p.stdout)

