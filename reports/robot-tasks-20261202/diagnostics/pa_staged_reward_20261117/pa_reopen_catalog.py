from pathlib import Path
import json
P=Path('/data-training/zz/claude_robot_rl/out/pa_grasp_fresh50m_zz_20261126_r1/artifacts')
for p in sorted(P.glob('eval_*.json'))[-2:]:
 d=json.loads(p.read_text());print(d['training_completed'],d['stats'])

