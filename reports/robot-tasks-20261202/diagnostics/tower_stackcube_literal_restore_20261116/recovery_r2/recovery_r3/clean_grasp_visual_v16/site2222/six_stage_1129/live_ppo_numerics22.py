from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1/artifacts/native')
out={}
for k in ('original_stack_stats.jsonl','health.jsonl'):
 p=w/k
 if p.is_file():
    with p.open('rb') as f:
       f.seek(0,2);f.seek(max(f.tell()-1500000,0));data=f.read().splitlines()
    sample=[]
    for l in data:
        try:r=json.loads(l)
        except:continue
        if isinstance(r,dict):sample.append(r)
    if sample:out[k]=dict(latest=sample[-1],keys=list(sample[-1]),n=len(sample))
out['files']=[p.name for p in w.glob('*.jsonl')][:35]
print(json.dumps(out))

