from pathlib import Path
import json,hashlib,base64,zlib
p=Path('/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3')
row=json.loads((p/'row.json').read_bytes())
spec=json.loads((p/'LONG_SPEC.json').read_bytes())
sources={}
for k,d in spec['payload_pins'].items():
    path=p/k
    assert hashlib.sha256(path.read_bytes()).hexdigest()==d,k
    if path.suffix in ('.py','.json','.sh') and k!='CPU_RECIPE_ACCEPTANCE.json':
        sources[k]=base64.b64encode(path.read_bytes()).decode()
assert row['id']==spec['id']
print(json.dumps(dict(spec=spec,row=row,bundle=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode())))
