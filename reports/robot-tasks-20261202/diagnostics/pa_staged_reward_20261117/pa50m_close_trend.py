import json,statistics
from pathlib import Path
p=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts')
out=[]
for f in sorted(p.glob('eval_*.json'))[-4:]:
 d=json.loads(f.read_text());s=d['stats'];ticks=[x['attempts'][0]['start_tick'] for x in d['lanes'] if x['attempts']]
 out.append([d['training_completed'],s['first_failure_by_reason'],s['reopened_after_failure'],statistics.median(ticks),min(ticks),max(ticks)])
print(json.dumps(out))
