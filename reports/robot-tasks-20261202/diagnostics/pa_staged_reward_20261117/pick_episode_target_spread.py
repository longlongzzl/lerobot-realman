from pathlib import Path
import json, math,statistics
w=Path('/myhome/lpy/claude_exp_queue_20261027/pick_liftshare_physical_home_scratch_7009_20261201_r1')
rows=json.loads((w/'HOME_RETURN_EVAL.jsonl').read_text().splitlines()[-1])['lanes']
q=[r['q_home'] for r in rows];cent=[statistics.median(v) for v in zip(*q)]
ds=[math.sqrt(sum((x-y)**2 for x,y in zip(v,cent))) for v in q]
sources={p.name:[l.strip() for l in p.read_text().splitlines() if 'dist_to_rest_qpos' in l or '._get_obs_extra' in l] for p in w.glob('*.py') if p.name not in ('parent_v35.py','grasp_only.py')}
print(json.dumps(dict(n=len(q),distance_to_batch_median_rad=statistics.median(ds),max_to_batch_median_rad=max(ds),n_distinct=len(set(map(tuple,q))),wrappers={k:v for k,v in sources.items() if v})))
