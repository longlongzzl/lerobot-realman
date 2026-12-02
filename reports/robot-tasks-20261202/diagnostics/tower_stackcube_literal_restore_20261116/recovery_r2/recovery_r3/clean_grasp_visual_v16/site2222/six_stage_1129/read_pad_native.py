from pathlib import Path
import json
b=Path('/data4/py');job='eval_tower_pad_closure_physics_2222_20261201_r1';w=b/job;a=w/'artifacts'
r=next(i for i in map(json.loads,(b/'claude_queue/queue.jsonl').read_bytes().splitlines()) if i['id']==job)
report=json.loads((a/'REPORT.json').read_bytes()) if (a/'REPORT.json').is_file() else {}
out=dict(status=r['status'],receipt=(a/'EVALUATION_RECEIPT.json').is_file(),groups=[])
for s in report.get('scenes',[]):
    p=s['closure_probe'];first=p.pop('first');out['groups'].append(dict(seed=s['seed'],**p,ordered_lower=sum(i>0 for i in first['carried_lower10']),green_clean_grip=sum(i>0 for i in first['carried_green_grasp3']),upper_ok=s['success']))
if (a/'native.log').is_file():
    with (a/'native.log').open('rb') as f:f.seek(max(0,(a/'native.log').stat().st_size-1400));out['tail']=f.read().decode(errors='replace')[-840:]
print(json.dumps(out))
