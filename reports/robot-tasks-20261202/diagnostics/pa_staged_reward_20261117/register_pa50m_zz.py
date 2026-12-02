import hashlib,json,time,fcntl,sys
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl')
Q=B/'out/dispatcher_ops16';W=B/'out/pa_grasp_fresh50m_zz_20261126_r1'
sys.path.insert(0,str(Q))
import unified_dispatcher as dispatcher
read=lambda p:json.loads(p.read_text())
pins=read(W/'INPUT_PINS.json')
pins['INPUT_PINS.json']=hashlib.sha256((W/'INPUT_PINS.json').read_bytes()).hexdigest()
c=read(W/'CONTRACT.json')
row=dict(id=W.name,host='zz',task='PickAnything fresh visual PPO grasp and retry',method='single_actor_simple_grasp',
 kind='authorized-ours-PPO-fullstate',priority=10,priority_tier_requested=2,status='queued',dependencies=[],preferred_gpu=1,
 allowed_gpus=list(range(8)),workdir=str(W),artifact_path=str(W),command=[str(B/'envs/maniskill3/bin/python'),'-B','-u',str(W/'train.py')],
 env=read(W/'ENV.json'),log=str(W/'train.log'),supervisor_log=str(W/'guard.log'),measured_peak_mib=11500,peak_mib=15000,
 output_ceiling_bytes=4*1024**3,max_runtime_seconds=c['wall_seconds'],training_budget=50000000,evaluation_budget=read(W/'BUDGET.json')['evaluation_cap'],
 authorization=dict(authorized=True,evidence='User requested one fresh 50M-step PickAnything learner on zz'),automatic_retry=False,guard_retry=False,auto_extend=False,
 resume_checkpoint=str(W/'artifacts/latest.pt'),transfer_manifest=pins)
assert dispatcher.verified(row)
with (Q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
 assert not any(j['id']==W.name for j in rows)
 rows.append(row);dispatcher.save_queue(rows)
print(json.dumps(dict(id=W.name,submitted=True,training=row['training_budget'],time=time.time())))

