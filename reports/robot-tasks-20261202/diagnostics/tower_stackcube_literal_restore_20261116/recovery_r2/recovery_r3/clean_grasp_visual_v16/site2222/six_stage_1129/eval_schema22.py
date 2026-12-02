import json
from pathlib import Path
w=Path('/home/lpy/claude_exp/eval_tower_release_replay_v19_2441_22_20261122')
print(json.dumps({n:json.loads((w/n).read_bytes()) for n in ['EVALUATION_SPEC.json','RESOURCE.json','RUNTIME.json','PROTOCOL.json','recipe.json']}))
