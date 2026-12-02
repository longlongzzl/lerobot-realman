import json
from pathlib import Path
p=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1/artifacts/native')
n=p/'INITIALIZATION.json'
rows=[]
for i in (82,410,820,984,1230,1640,2441):
    path=p/('evaluation_%04d.json'%i)
    ev=json.loads(path.read_bytes())
    rows.append([i,(path.stat().st_mtime-n.stat().st_mtime)/3600,ev['placement_counts']['ab_released_stable10']])
print(json.dumps(rows))
