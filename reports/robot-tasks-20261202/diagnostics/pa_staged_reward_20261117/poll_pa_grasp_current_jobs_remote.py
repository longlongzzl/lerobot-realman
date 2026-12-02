import json
from pathlib import Path

queues=[Path('/home/lpy/claude_exp_queue_20261027/claude_queue'),Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')]
q=next(x for x in queues if (x/'queue.jsonl').exists())
rows=[]
for l in (q/'queue.jsonl').read_text().splitlines():
    if not l.strip():
        continue
    t=json.loads(l)
    if not t['id'].startswith(('pa_simple_grasp_', 'pa_grasp_retry_', 'eval_pa_simple_grasp_','pa_simple_regrasp_', 'pa_grasp_hard_')):
        continue
    rec={k:t.get(k) for k in ['id','status','exit_code','gpu','finished','reason','lease']}
    if t.get('lease') and Path(t['lease']).exists():
        rec['lease_status']=json.loads(Path(t['lease']).read_text()).get('status')
    rows.append(rec)
print(json.dumps(dict(queue=str(q),latest=rows[-14:])))

