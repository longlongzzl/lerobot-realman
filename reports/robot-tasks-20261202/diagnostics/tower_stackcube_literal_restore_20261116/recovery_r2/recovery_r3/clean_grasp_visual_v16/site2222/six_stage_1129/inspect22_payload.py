from pathlib import Path
import json,hashlib,base64,zlib
p=Path('/home/lpy/claude_exp/ours_tower_camera_boxes_s1_22_20261122')
s=json.loads((p/'LONG_SPEC.json').read_bytes())
r=json.loads((p/'row.json').read_bytes())
src={k:base64.b64encode((p/k).read_bytes()).decode() for k in s['payload_pins'] if (p/k).suffix in ('.py','.json','.sh') and k!='CPU_RECIPE_ACCEPTANCE.json'}
print(json.dumps(dict(spec=s,row=r,bundle=base64.b64encode(zlib.compress(json.dumps(src).encode(),9)).decode())))
