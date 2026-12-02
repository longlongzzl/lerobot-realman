from pathlib import Path
import json
base=Path('/myhome/lpy/claude_exp_queue_20261027')
d=base/'pick_dense_home_decay1_finetune_7009_20261201_r1'
source=(d/'runtime/lerobot_sim2real/rl/ppo_rgb.py').read_text().splitlines()
keys=('def train','def evaluate','logger =','Agent(', 'optimizer =','if args.evaluate','eval_envs.reset','for scene_seed','checkpoint_iteration','ckpt_', 'agent.get_action')
c=[i for i,l in enumerate(source) if any(x in l for x in keys)]
regions=[[max(0,i-3),min(len(source),i+7)] for i in c if i>1950] 
print(json.dumps(dict(regions=[(a+1,source[a:b]) for a,b in regions],tail=source[-84:],source_init=source[2050:2135],checkpoints=[p.name for p in next((d/'runs').iterdir()).glob('*.pt')],benchmark=(d/'benchmark_trace.py').read_text()[:6000],tools_paths=[str(p) for p in base.glob('*home*') if 'eval' in p.name][-28:])))
