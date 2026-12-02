from pathlib import Path
import json,hashlib,base64,zlib
h=Path(__file__).resolve().parent
meta=json.loads((h/'baseline_actor_for22.result.json').read_bytes())['data']
blob=meta.pop('blob');assert hashlib.sha256(zlib.decompress(base64.b64decode(blob))).hexdigest()==meta['file_sha']
text="from pathlib import Path\nimport json,hashlib,base64,zlib\nf=Path('/home/lpy/claude_exp/diag_tower_prior_sixstage_controls_22_20261130')\nf.mkdir(exist_ok=True)\n"
text+="meta="+repr(meta)+"\nraw=zlib.decompress(base64.b64decode("+repr(blob)+"))\n"
text+="""
assert hashlib.sha256(raw).hexdigest()==meta['file_sha']
p=f/'baseline_actor.pt'
if p.is_file():assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['file_sha']
else:
    with p.open('xb') as file:file.write(raw)
r=f/'source.json'
s=json.dumps(meta,sort_keys=True)
if r.is_file():assert r.read_text()==s
else:
    with r.open('x') as file:file.write(s)
print(json.dumps(meta))
"""
(h/'upload_baseline_actor22.py').write_text(text,'utf8')

