"""Exercise the actual PPO evaluation path with optimizer updates forbidden."""
import os
import sys
import json
import pathlib
import subprocess
import shutil
import hashlib

project = pathlib.Path('/myhome/lpy/lerobot-sim2real')
stage = project / '.codex_stage/drawer_v24_success_event'
sys.path.insert(0, str(stage))
rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
free = [row for row in [[int(x.strip()) for x in line.split(',')] for line in rows.splitlines()] if row[1] < 500 and row[2] < 10]
assert free, 'No idle GPU; leave other work alone'
os.environ['CUDA_VISIBLE_DEVICES'] = str(free[0][0])
os.environ['OMP_NUM_THREADS'] = '4'
import torch
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.18)
import drawer_v24_env
from drawer_ppo_v24 import PPOArgs, train
import drawer_ppo_impl_v24 as implementation

def forbid_update(*args, **kwargs):
    raise AssertionError('Evaluation must never execute an optimizer update')
torch.optim.Adam.step = forbid_update
torch.optim.AdamW.step = forbid_update

original = project / 'runs/OpenUpperDrawer_v18_outward_wrist_gpu3_1/final_ckpt.pt'
digest = hashlib.sha256(original.read_bytes()).hexdigest()
test_dir = stage / 'validation_inputs'
test_dir.mkdir(exist_ok=True)
checkpoint = test_dir / 'v18_final_ckpt.pt'
if not checkpoint.exists():
    shutil.copy2(original, checkpoint)
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest

p = PPOArgs()
p.env_id = 'RM75OpenUpperDrawer-v24'
p.net_type = '4'; p.use_attn = 1; p.choice = 10; p.z_detach = 0
p.critic_use_pi = 1; p.act_type = 1
p.env_kwargs = json.loads((stage / 'drawer_env_config.json').read_text())
p.env_kwargs['background_images_dir'] = str(project / '.codex_stage/drawer_v9/backgrounds')
p.evaluate = True; p.capture_video = False; p.save_model = False; p.track = False
p.checkpoint = str(checkpoint)
p.exp_name = 'OpenUpperDrawer_v24_evaluation_only'
p.num_envs = 1; p.num_eval_envs = 8; p.num_minibatches = 1
p.total_timesteps = 80; p.num_steps = 80; p.num_eval_steps = 120
p.control_mode = 'pd_joint_target_delta_pos'
counts = {'first_episodes': 0, 'all_completed_including_retries': 0, 'reset_batches': 0}
original_mask = implementation.first_episode_mask
def tracked_mask(done, seen):
    mask, next_seen = original_mask(done, seen)
    counts['reset_batches'] += 1
    counts['first_episodes'] += int(mask.sum())
    counts['all_completed_including_retries'] += int(done.sum())
    return mask, next_seen
implementation.first_episode_mask = tracked_mask
train(p)
assert counts['first_episodes'] == 8
assert counts['all_completed_including_retries'] == 8 and counts['reset_batches'] == 1
assert hashlib.sha256(original.read_bytes()).hexdigest() == digest
report = dict(passed=True,gpu=free[0][0],evaluate_only=True,optimizer_updates=0,
    old_checkpoint_unchanged=True,counts=counts,fixed_eval_seed=p.fixed_eval_seed,
    note='Actual PPO evaluation path: eight full 120-step episodes, one horizon reset batch, no collision resets.')
print(json.dumps({'kind':'text','name':'ppo_evaluation_regression.json','data':json.dumps(report,indent=2)}),flush=True)
print('V24_PPO_EVALUATION_ONLY_PASSED',json.dumps(report),flush=True)
sys.stdout.flush();os._exit(0)
