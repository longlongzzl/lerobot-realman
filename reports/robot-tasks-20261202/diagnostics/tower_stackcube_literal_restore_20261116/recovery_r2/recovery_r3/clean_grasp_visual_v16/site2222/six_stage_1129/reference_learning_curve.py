from pathlib import Path
import json
root=Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1/artifacts/native')
ans=[]
for p in sorted(root.glob('evaluation_*.json')):
    v=json.loads(p.read_bytes());q=v['physical_quality_counts'];a=v['placement_counts']
    ans.append([v['iteration'],v['training_model_step'],q['grasp3_counts'][0],q['stable_lift4cm10_counts'][0],a['ab_released_stable10'],q['grasp3_counts'][1],v['success']])
assert len(ans)==30
print(json.dumps(dict(columns=['iteration','step','red_grasp','red_lift','red_stable','green_grasp','tower'],points=ans)))

