import json
from pathlib import Path
p=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts/health.jsonl')
print(json.dumps([{k:x[k] for k in ('iteration','training_completed','training_metrics')} for x in map(json.loads,p.read_bytes().splitlines()) if x['training_metrics']['stable_lift_after_retry']]))
