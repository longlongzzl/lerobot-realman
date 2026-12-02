from pathlib import Path
import json
w=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1/artifacts/native')
p=w/'milestone_0082.pt'
d=json.loads((w/'evaluation_0082.json').read_bytes())
print(json.dumps(dict(cp=p.is_file(),model=d['model_digest'],adam=d['optimizer_steps'],seeds=[s['seed'] for s in d['scenes']])))

