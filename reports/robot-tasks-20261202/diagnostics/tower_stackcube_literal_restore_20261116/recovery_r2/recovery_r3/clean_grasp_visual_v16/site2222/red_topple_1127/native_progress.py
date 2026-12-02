import json
from pathlib import Path
root=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1')
n=root/'artifacts/native'
def tail(p,size):
    if not p.is_file():return ''
    with p.open('rb') as f:
        f.seek(0,2);f.seek(max(0,f.tell()-size))
        return f.read().decode(errors='replace')
print(json.dumps(dict(files=[p.name for p in n.glob('*')][:40],progress=tail(root/'artifacts/native.log',1000),health=tail(n/'health.jsonl',190),supervisor=tail(root/'artifacts/supervisor.log',450))))
