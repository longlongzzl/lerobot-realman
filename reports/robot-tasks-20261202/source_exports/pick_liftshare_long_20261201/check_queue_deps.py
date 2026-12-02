from pathlib import Path
import json,sys,traceback
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
sys.path.insert(0,str(q))
import unified_dispatcher as s
def tail(path,n):
 with path.open('rb') as f:
  length=f.seek(0,2);f.seek(max(0,length-50000));return f.read().decode('utf8','replace').splitlines()[-n:]
rows=[json.loads(l) for l in (q/'queue.jsonl').read_text().splitlines() if l.strip()]
errors=[]
for j in sorted(rows,key=s.job_order):
 if j['status']=='queued' and not j.get('hold_reason'):
  try: [s.dependency_ok(dep) for dep in j['dependencies']]
  except Exception as e:errors.append([j['id'],j['dependencies'],traceback.format_exc()])
print(json.dumps(dict(errors=errors,source_dependency=(q/'unified_dispatcher.py').read_text().split('def dependency_ok(dep):')[1][:960],event_tail=tail(q/'events.jsonl',7),holdout=[{k:j.get(k) for k in ('id','status','dependencies','allowed_gpus','hold_reason')} for j in rows if j['id']=='eval_pick_home_liftshare_paired_7009_20261201_r1'])))