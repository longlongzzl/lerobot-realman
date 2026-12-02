"""Register one bounded simulation study on the existing scheduler."""
from pathlib import Path
import ast
import hashlib
import json
import os
import shutil
import fcntl
import sys
import time

root=Path(__file__).resolve().parent
base=root.parent
queue=base/'claude_queue'
source=base/'pick_episode_home_reward_69632000_20261130'
job_id='pick_home_handoff_study_22_20261201_r1'
sys.path.insert(0,str(queue))
import unified_dispatcher as scheduler
def jobs():
    return [json.loads(s) for s in (queue/'queue.jsonl').read_text().splitlines() if s.strip()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
records=jobs()
assert not any(j['id']==job_id for j in records)
reference=next(j for j in records if j.get('workdir')==str(source))
peakref=next(j for j in records if j['id']=='ours_pick_aligned_home_22_20261127_r4')
assert reference['status']=='completed' and peakref['status']=='completed' and scheduler.storage_ok()
shutil.copyfile(base/'pick_home_joint_study_20261201'/'parent_full_hold.pt',root/'parent_full_hold.pt')
assert sha(root/'parent_full_hold.pt')=='8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'
for d in ('tmp','cache','manifest'):
    (root/d).mkdir(exist_ok=True)
assert not (root/'runtime').exists()
shutil.copytree(source/'runtime',root/'runtime',symlinks=True)
for p in source.glob('*.py'):
    shutil.copyfile(p,root/p.name)
shutil.copyfile(source/'env_config.json',root/'env_config.json')
def publish(p,src):
    ast.parse(src)
    tmp=p.with_suffix('.installing')
    tmp.write_text(src)
    os.replace(tmp,p)
p=root/'train.py'
src=p.read_text()
src=src[:src.index('    if u.num_envs != EVAL_ENVS:')]+'''    return env

gym.make = make
runpy.run_module('lerobot_sim2real.scripts.train_ppo_rgb', run_name='__main__')
assert (HERE/'RESULT.json').is_file()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
'''
publish(p,src)
p=root/'runtime/lerobot_sim2real/rl/ppo_rgb.py'
src=p.read_text()
anchor='    assert args.evaluate and args.checkpoint\n'
assert src.count(anchor)==1
publish(p,src.replace(anchor,anchor+'''    from home_study import run as run_joint_study
    run_joint_study(agent, eval_envs, args.checkpoint)
    eval_envs.close()
    envs.close()
    return
'''))
command=[a.replace(str(source),str(root)).replace(reference['id'],job_id) for a in reference['command']]
updates={'--ppo.checkpoint=':str(root/'parent_full_hold.pt'),'--ppo.num_envs=':'8','--ppo.num-steps=':'16','--ppo.total_timesteps=':'128'}
for index,arg in enumerate(command):
    for prefix,value in updates.items():
        if arg.startswith(prefix):
            command[index]=prefix+value
env={k:v.replace(str(source),str(root)) for k,v in reference['env'].items()}
row={k:reference[k] for k in ('host','owner','priority','priority_tier_requested','reference_only','current_training_peak_pending','guard_retry','automatic_retry','output_ceiling_bytes')}
row.update(id=job_id,status='queued',task='Independent Pick held HOME capability and supervised fine-tuning',task_version='Pick-Fleet8-joint-return-diagnostic-v1',
    method='frozen autonomous Pick handoff comparison with continuous carry scoring',seed=1,dependencies=[],
    allowed_gpus=[1],preferred_gpu=1,require_empty_gpu=True,command=command,env=env,workdir=str(root),
    log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),resume_checkpoint=str(root/'no_resume'),
    released_at=time.time(),max_runtime_seconds=3600,measured_peak_mib=peakref['observed_peak_mib'],
    validated_rebuilds=0,evaluation_peak_covered=False,original_budget_steps=0,model_training_cap=0,
    segment_training_steps=0,model_total_iterations=1,optimizer_updates_per_iteration=0,parallel_envs=32,
    num_steps=320,num_minibatches=1,short_total_evaluation_lane_controls=225280,no_resume_from_foreign_checkpoint=False,
    reference_peak_evidence=peakref['id'],automatic_retry=False)
files=list(root.glob('*.py'))+[root/'home_adapter.pt',root/'parent_full_hold.pt',root/'env_config.json']+list((root/'runtime').rglob('*.py'))
row['transfer_manifest']={str(p.relative_to(root)):sha(p) for p in files}
assert scheduler.verified(row) and scheduler.new_budget(row)
(root/'PLAN.json').write_text(json.dumps({k:v for k,v in row.items() if k not in ('env','transfer_manifest')},indent=2))
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    current=jobs()
    assert all(j['id']!=job_id for j in current)
    tmp=queue/(job_id+'.incoming')
    tmp.write_text(''.join(json.dumps(j)+'\n' for j in current+[row]))
    os.replace(tmp,queue/'queue.jsonl')
print('REGISTERED',job_id,row['peak_mib'])




