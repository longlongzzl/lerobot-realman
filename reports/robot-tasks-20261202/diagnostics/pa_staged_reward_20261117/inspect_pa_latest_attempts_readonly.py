from pathlib import Path
import json,collections
w=Path('/data-training/zz/claude_robot_rl/out/pa_closed20_du_resume_20261201_r1/artifacts')
e=json.loads(sorted(w.glob('eval_*.json'))[-1].read_text())
a=[a for l in e['lanes'] for a in l['attempts']]
print(json.dumps(dict(steps=e['training_completed'],stats=e['stats'],total_attempts=len(a),failure_types=dict(collections.Counter(str(x['failure']) for x in a)),start_ticks=[x['start_tick'] for x in a],examples=[l for l in e['lanes'] if l['attempts']][:3])))
