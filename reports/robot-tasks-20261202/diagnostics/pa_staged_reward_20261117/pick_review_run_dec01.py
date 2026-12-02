from pathlib import Path
import json,time,statistics
b=Path('/myhome/lpy/claude_exp_queue_20261027');jobs=list(map(json.loads,(b/'claude_queue/queue.jsonl').read_text().splitlines()))
out={}
for j in jobs:
 if j['id'] not in ('ours_pick_liftshare_physical_home_scratch_7009_20261201_r1','ours_pick_home_liftshare_7009_20261201_r1'):continue
 w=Path(j['workdir'])
 def rows(k):return list(map(json.loads,(w/k).read_text().splitlines())) if (w/k).exists() else []
 up=rows('PPO_UPDATES.jsonl');hs=rows('HOME_RETURN_EVAL.jsonl')
 out[j['id']]=dict(status=j['status'],runtime=j['max_runtime_seconds'],elapsed=time.time()-j['start_time'],updates=up[-1] if up else None,heldout=[dict(seed=h['seed'],counts=h['counts']) for h in hs[-3:]],cap=j['model_training_cap'])
print(json.dumps(out))
