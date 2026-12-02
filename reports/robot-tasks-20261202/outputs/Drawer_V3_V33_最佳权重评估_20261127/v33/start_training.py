"""Launch the verified V24 once, from an immutable snapshot on an idle GPU."""
from pathlib import Path
import hashlib
import json
from remote_bridge import execute

root = Path(__file__).resolve().parent
deployment = json.loads((root/'evidence/deployment_audit.json').read_text(encoding='utf-8'))
expected = deployment['sha256']
evidence = {name: json.loads((root/'evidence'/name).read_text(encoding='utf-8')) for name in
    ('validation_v24.json', 'success_event_reward_regression.json', 'ppo_evaluation_regression.json')}
assert deployment['passed'] and all(item['passed'] for item in evidence.values())
for name, digest in expected.items():
    # Status documentation may advance after launch; code/config/assets may not.
    if Path(name).suffix == '.md':
        continue
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, 'Local deployed source changed: '+name
source = '''import os,pathlib,json,subprocess,hashlib,time,shutil
project=pathlib.Path('/myhome/lpy/lerobot-sim2real')
stage=project/'.codex_stage/drawer_v24_success_event'
expected=EXPECTED; evidence=EVIDENCE
manifest=stage/'formal_launch.json'
if manifest.exists():
    data=json.loads(manifest.read_text())
    print(json.dumps({'kind':'text','name':'formal_launch.json','data':json.dumps(data,indent=2)}),flush=True)
    print('EXISTING_LAUNCH_INSPECT_STATUS_DO_NOT_DUPLICATE',flush=True)
    raise SystemExit(0)
assert not (stage/'launch_intent.json').exists(), 'An earlier launch intent exists; inspect before any retry'
for proc in pathlib.Path('/proc').glob('[0-9]*'):
    try:cmd=(proc/'cmdline').read_bytes().replace(b'\\0',b' ').decode(errors='replace')
    except OSError:continue
    assert 'train_drawer_v24.py' not in cmd, 'A V24 process already exists; do not duplicate'
for name,digest in expected.items():
    assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==digest, 'Deployed source changed: '+name
checkpoint=project/'runs/OpenUpperDrawer_v18_outward_wrist_gpu3_1/final_ckpt.pt'
checkpoint_sha='d0c238701719a260287a88b8bbaacc7ef5ba674c78b95302c656747baa1346ef'
assert time.time()-checkpoint.stat().st_mtime>60
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checkpoint_sha
rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
gpus=[]
for line in rows.splitlines():
    idx,uuid,total,used,util=[x.strip() for x in line.split(',')]
    gpus.append(dict(index=int(idx),uuid=uuid,total=int(total),used=int(used),util=int(util)))
free=[g for g in gpus if g['used']<500 and g['util']<10 and g['total']>20000]
print('GPU_INVENTORY',json.dumps(gpus),flush=True)
assert free, 'No idle GPU; do not displace another task'
chosen=free[0];gpu=chosen['index']
memory={line.split(':')[0]:int(line.split()[1]) for line in pathlib.Path('/proc/meminfo').read_text().splitlines()}
assert memory['MemAvailable']>22*1024*1024, 'Insufficient available host memory'
assert shutil.disk_usage(project).free>10*1024**3, 'Insufficient disk space'
exp=f'OpenUpperDrawer_v24_success_event_gpu{gpu}'
run=project/'runs'/(exp+'_1')
log=project/'logs'/f'open_upper_drawer_v24_success_event_gpu{gpu}.log'
assert not run.exists() and not log.exists(), 'Existing run artifacts require inspection'
intent=dict(gpu=gpu,run=str(run),log=str(log),requested_at=time.strftime('%Y-%m-%d %H:%M:%S %z'))
with (stage/'launch_intent.json').open('x') as file:
    json.dump(intent,file,indent=2);file.flush();os.fsync(file.fileno())
run.mkdir(parents=True,exist_ok=False)
snapshot=run/'v24_task_snapshot';snapshot.mkdir()
for name,digest in expected.items():
    dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(stage/name,dest)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
(snapshot/'source_sha256.json').write_text(json.dumps(expected,indent=2))
(snapshot/'validation_evidence.json').write_text(json.dumps(evidence,indent=2))
init=run/'initialization';init.mkdir()
initial_checkpoint=init/'v18_final_ckpt.pt'
shutil.copy2(checkpoint,initial_checkpoint)
assert hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest()==checkpoint_sha
cmd=['/home/lpy/.conda/envs/maniskill3/bin/python','-u',str(snapshot/'train_drawer_v24.py'),
     '--env-kwargs-json-path='+str(snapshot/'drawer_env_config.json'),
     '--ppo.exp-name='+exp,'--ppo.checkpoint='+str(initial_checkpoint),
     '--ppo.control-mode=pd_joint_target_delta_pos']
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
check=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
used,util=[int(x.strip()) for x in check.strip().split(',')]
assert used<500 and util<10, 'Chosen GPU was taken during snapshot preparation'
log.parent.mkdir(exist_ok=True)
with log.open('xb') as out:
    child=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
proc=pathlib.Path('/proc')/str(child.pid)
data=dict(pid=child.pid,process_start_ticks=(proc/'stat').read_text().split()[21],
    started_at=time.strftime('%Y-%m-%d %H:%M:%S %z'),gpu=gpu,gpu_uuid=chosen['uuid'],
    experiment=exp,run=str(run),snapshot=str(snapshot),log=str(log),command=cmd,
    source_checkpoint=str(checkpoint),checkpoint=str(initial_checkpoint),checkpoint_sha256=checkpoint_sha,
    source_sha256=expected,learning_rate=1e-5,planned_steps=3000000,envs=512,eval_envs=32,
    rollout_steps=80,episode_horizon=120,private_dim=9,roi=['gripper','handle'],
    control_mode='pd_joint_target_delta_pos',partial_reset=False,eval_partial_reset=False,
    reconfiguration_freq=0,eval_reconfiguration_freq=0,physical_success_floor=-1,
    contact_penalty_raw=24.0,wrist_posture_penalty=0.0,wrist_posture_bonus=0.0,
    wrist_outward_min_angle_deg=10.0,wrist_posture_full_distance=.06,wrist_posture_fade_distance=.15,
    collision_rule='Native success pays raw +12 only on its first frame; later success frames have zero task reward; every current forbidden-contact frame receives raw -24; no early reset or historical success invalidation',
    optimizer_state='fresh Adam; strict V18 model-weight initialization; all actor parameters trainable',
    other_jobs_untouched=True)
with manifest.open('x') as file:
    json.dump(data,file,indent=2);file.flush();os.fsync(file.fileno())
(run/'launch_manifest.json').write_text(json.dumps(data,indent=2))
print(json.dumps({'kind':'text','name':'formal_launch.json','data':json.dumps(data,indent=2)}),flush=True)
print('V24_TRAINING_STARTED',child.pid,'GPU',gpu,str(run),flush=True)
'''.replace('EXPECTED', repr(expected)).replace('EVIDENCE', repr(evidence))
execute(source, 'start_training')
