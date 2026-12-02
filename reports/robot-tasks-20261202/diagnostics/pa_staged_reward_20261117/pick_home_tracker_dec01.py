from pathlib import Path
import json
b=Path('/myhome/lpy/claude_exp_queue_20261027/pick_liftshare_physical_home_scratch_7009_20261201_r1')
print(json.dumps(dict(source=(b/'pick_carry_home_reward.py').read_text())))
