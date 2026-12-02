from pathlib import Path
import json,hashlib,ast
b=Path('/myhome/lpy/claude_exp_queue_20261027')
out={}
for n in ('pick_episode_home_step_progress_7009_20261130_r1','pick_home_liftshare_7009_20261201_r1','pick_reflong_full_hold_20261125_r1'):
 r=b/n
 out[n]=dict(hashes={p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in ('env_config.json','benchmark_trace.py','grasp_only.py','parent_v35.py','train.py','runtime/lerobot_sim2real/rl/ppo_rgb.py')},trace=(r/'benchmark_trace.py').read_text().splitlines()[:14],metrics=[p.name for p in r.glob('*INIT*')],latest=(r/'train.log').read_text().splitlines()[-3:])
print(json.dumps(out,ensure_ascii=True))