from pathlib import Path
import json
p=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1/artifacts/native')
rows=[]
for file in sorted(p.glob('evaluation_*.json')):
    ev=json.loads(file.read_bytes())
    q=ev['physical_quality_counts']
    v=ev['placement_counts']
    rows.append([ev['iteration'],q['stable_lift4cm10_counts'][0],v['ab_released_stable10'],q['stable_lift4cm10_counts'][1]])
print(json.dumps(rows[:15]))
