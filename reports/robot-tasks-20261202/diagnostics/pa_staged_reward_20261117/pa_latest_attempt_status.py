from pathlib import Path
import json
a=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts')
for f in sorted(a.glob('eval_*.json'))[-2:]:
 e=json.loads(f.read_bytes());print(e['training_completed'],e['stats'])
