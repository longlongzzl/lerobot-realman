from pathlib import Path
import json
p=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1/repair/train.py')
s=p.read_text()
a=s.index('   pre=retry_latched.clone()');b=s.index('   simple_reward_rows.append',a)
print(json.dumps(dict(training_file=str(p),reward_update=s[a:b],first_line=s[:a].count('\n')+1)))
