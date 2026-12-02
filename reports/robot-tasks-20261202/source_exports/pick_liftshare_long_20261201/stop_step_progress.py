"""Use the old run's own supervisor to stop its leased process tree."""
import json
import os
from pathlib import Path
import signal
import time

base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
name='ours_pick_episode_home_step_progress_7009_20261130_r1'
root=base/'pick_episode_home_step_progress_7009_20261130_r1'
def job():
    return next(row for row in map(json.loads,(queue/'queue.jsonl').read_text().splitlines()) if row['id']==name)
def cmdline(pid):
    p=Path('/proc')/str(pid)/'cmdline'
    return p.read_bytes().decode().strip('\0').split('\0') if p.is_file() else []
def read_rows(filename):
    return [json.loads(l) for l in (root/filename).read_text().splitlines() if l.endswith('}')]
j=job()
assert Path(j['workdir'])==root and Path(j['log'])==root/'train.log'
lease_path=Path(j['lease'])
assert lease_path.parent.name.endswith('_queue_'+name)
lease=json.loads(lease_path.read_text())
supervisor=j['supervisor_pid']
worker=lease.get('worker_pid')
sent=False
if j['status']=='running':
    args=cmdline(supervisor)
    assert str(queue/'unified_dispatcher.py') in args and '--worker' in args and str(queue/(name+'.launch.json')) in args
    assert supervisor==lease['supervisor_pid'] and worker and str(root/'train.py') in cmdline(worker)
    assert Path('/proc',str(supervisor),'cwd').resolve()==root and Path('/proc',str(worker),'cwd').resolve()==root
    os.kill(supervisor, signal.SIGTERM)
    sent=True
for _ in range(28):
    j=job()
    if j['status'] not in ('running','launching') and str(root/'train.py') not in cmdline(worker):
        break
    time.sleep(1)
lease=json.loads(lease_path.read_text())
evals=read_rows('fleet_metrics.jsonl')
updates=read_rows('PPO_UPDATES.jsonl')
fixed=[r for r in evals if r['checkpoint_iteration'] is not None]
s=fixed[-1]
max_reward=max(fixed,key=lambda r:r['mean']['home_reward_raw'])
artifact=sorted(root.glob('runs/*/ckpt_*.pt'),key=lambda p:int(p.name.split('_')[1]))[-1]
print(json.dumps(dict(id=name,signal_sent=sent,status=j['status'],exit_code=j.get('exit_code'),reason=j.get('reason'),
    worker_exited=str(root/'train.py') not in cmdline(worker),lease_status=lease['status'],gpu=j['gpu'],
    last_completed_step=updates[-1]['step'], evaluated_step=(s['checkpoint_iteration']-1)*40960,
    latest=s, total_fixed_evaluations=len(fixed),
    positive_mean_evaluations=sum(r['mean']['home_reward_raw']>0 for r in fixed),
    max_mean_home_reward_by_eval=max_reward['mean']['home_reward_raw'],
    total_lift_episodes=sum(r['ever']['lift_ever'] for r in evals),total_home_episodes=sum(r['ever']['home_success_ever'] for r in evals),
    last_checkpoint=str(artifact),checkpoint_bytes=artifact.stat().st_size)))
