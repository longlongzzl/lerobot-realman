from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')
s=(w/'replay_worker.py').read_text().splitlines()
print('\n'.join(s[:10]))
print('\n'.join(l for l in s if any(k in l for k in ('PYTHONPATH','SOURCE=','ms_asset','std_patch','sys.path','hm.')))) 
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));j=next(x for x in rows if x['id']==w.name)
print(j['env'])
