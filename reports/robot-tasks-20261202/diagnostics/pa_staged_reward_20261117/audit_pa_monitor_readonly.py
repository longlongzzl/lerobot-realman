from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1')
out={}
out['files']=[dict(name=str(p.relative_to(w)),size=p.stat().st_size) for p in w.rglob('*') if p.is_file() and p.suffix not in ['.pt','.pyc'] and 'runtime' not in str(p.relative_to(w))]
for name in ['pa_grasp_training.py','pa_grasp_attempts.py','train.py']:
 p=w/name;out[name]=p.read_text()
e=json.loads(sorted((w/'artifacts').glob('eval_*.json'))[-1].read_text());out['latest_eval']=e
h=[json.loads(l) for l in (w/'artifacts/health.jsonl').read_text().splitlines()];out['recent_health']=h[-20:]
print(json.dumps(out))

