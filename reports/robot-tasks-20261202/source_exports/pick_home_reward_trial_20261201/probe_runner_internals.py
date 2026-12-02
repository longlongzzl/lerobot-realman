from pathlib import Path
import json
base=Path('/myhome/lpy/claude_exp_queue_20261027');root=base/'pick_dense_home_decay1_finetune_7009_20261201_r1'
v=(root/'runtime/lerobot_sim2real/rl/ppo_rgb.py').read_text().splitlines()
s=(root/'runtime/mani_skill/vector/wrappers/gymnasium.py').read_text().splitlines()
markers=['def get_infos','def __init__','def reset','self.base_env','get_obs','unwrapped']
print(json.dumps(dict(wrapper=[(i+1,line) for i,line in enumerate(s) if any(k in line for k in markers)][:60],terminal=v[-200:],before_train=v[2070:2148],ctor=v[2225:2320],
 updates_last=json.loads((root/'PPO_UPDATES.jsonl').read_text().splitlines()[-1]),demo=[json.loads(x) for x in (root/'HOME_EVAL_LANES.jsonl').read_text().splitlines()[:1]][0]['eval_iteration'])))
