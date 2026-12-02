from pathlib import Path
import json
b=Path('/myhome/lpy/claude_exp_queue_20261027')
rows=[json.loads(l) for l in (b/'claude_queue/queue.jsonl').read_text().splitlines()]
r=next(x for x in reversed(rows) if 'scratch' in x['id'] and 'liftshare' in x['id'])
w=Path(r['workdir'])
print(json.dumps(dict(job=r['id'],status=r['status'],plan=json.loads((w/'LONG_PLAN.json').read_text()),helper=(w/'home_budget_reward.py').read_text(),dense=(w/'dense_episode_home.py').read_text(),task=(w/'task.py').read_text(),metrics=(w/'fleet_metrics.jsonl').read_text().splitlines()[-1][:600] if (w/'fleet_metrics.jsonl').exists() else None)))
