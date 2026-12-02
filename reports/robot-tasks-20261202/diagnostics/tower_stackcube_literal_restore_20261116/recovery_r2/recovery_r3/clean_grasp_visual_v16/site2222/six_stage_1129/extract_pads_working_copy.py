import ast,base64,hashlib,json,zlib
from pathlib import Path
h=Path(__file__).parent
work=h/'pad_alignment_1201'
def extract(n):
    tree=ast.parse((h/n).read_bytes())
    blob=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,bytes))
    return zlib.decompress(base64.b64decode(blob))
tree=ast.parse(extract('stage_ppo2222.py'))
src=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='BLOB')
data=json.loads(zlib.decompress(base64.b64decode(src)))
for name,b in data.items():
    p=work/name;p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():p.write_bytes(base64.b64decode(b))
print([name for name,b in data.items() if b'tower_six_stage_open_plateau_v2' in base64.b64decode(b)])

