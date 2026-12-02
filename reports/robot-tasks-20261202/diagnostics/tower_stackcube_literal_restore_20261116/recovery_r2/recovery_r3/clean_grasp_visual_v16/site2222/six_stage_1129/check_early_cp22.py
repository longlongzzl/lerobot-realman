from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1/artifacts/native')
print(json.dumps(dict(checkpoints=[(p.name,p.stat().st_size) for p in w.glob('*.pt')],keys=list(json.loads((w/'evaluation_0082.json').read_bytes())['scenes'][0].keys()))))

