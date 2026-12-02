from pathlib import Path
import json,hashlib,base64,zlib
p=Path('/myhome/lpy/claude_exp_7001/ours_tower_stack_release_handoff_s1_7001_20261122')
s=json.loads((p/'LONG_SPEC.json').read_bytes())
r=json.loads((p/'row.json').read_bytes())
src={k:base64.b64encode((p/k).read_bytes()).decode() for k in s['payload_pins'] if (p/k).suffix in ('.py','.json','.sh') and k!='CPU_RECIPE_ACCEPTANCE.json'}
print(json.dumps(dict(spec=s,row=r,bundle=base64.b64encode(zlib.compress(json.dumps(src).encode(),9)).decode())))

