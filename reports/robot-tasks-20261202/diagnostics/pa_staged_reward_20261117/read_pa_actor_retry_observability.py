from pathlib import Path
P=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1/repair')
s=(P/'train.py').read_text().splitlines()
for i,l in enumerate(s):
 if any(t in l for t in ('def sample','get_action','proprio','qpos','action_std','def state','state=','actor_obs','observe(','def prep','info[')) and i<160:print(i+1,l[:270])
print([p.name for p in P.glob('*.py')])

