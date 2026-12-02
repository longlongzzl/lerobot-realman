from pathlib import Path
import json,shutil
b=Path('/myhome/lpy/claude_exp_queue_20261027')
r=b/'pick_home_liftshare_7009_20261201_r1'
q=b/'claude_queue'
allj=[json.loads(x) for x in (q/'queue.jsonl').read_text().splitlines() if x.strip()]
j=next(v for v in allj if v['id']=='ours_pick_episode_home_step_progress_7009_20261130_r1')
print(json.dumps(dict(task=(r/'task.py').read_text(),hold=(r/'home_budget_reward.py').read_text(),tracker=(r/'pick_carry_home_reward.py').read_text(),eval=(r/'install_eval_metrics.py').read_text(),disk=shutil.disk_usage(str(b)).free,stop_status=j['status'],stop_result=(q/(j['id']+'.result.json')).read_text() if (q/(j['id']+'.result.json')).exists() else None,stop_lease=json.loads(Path(j['lease']).read_text()).get('status'))))