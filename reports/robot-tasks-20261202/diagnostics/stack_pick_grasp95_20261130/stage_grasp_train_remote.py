"""Publish one new random-initialized Stack run to the original queue."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

project=Path(PROJECT)
queue=project/'claude_queue'
suite=Path(SUITE)
ident='stack_pick_grasp95_fresh_'+HOST+'_20261130_r1'
work=project/ident
art=work/'artifacts'
python=suite/'venv/bin/python'

def read(path):
    return json.loads(path.read_text())
def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

source=importlib.util.spec_from_file_location('fresh_dispatch_readonly',queue/'unified_dispatcher.py')
dispatch=importlib.util.module_from_spec(source)
source.loader.exec_module(dispatch)
assert dispatch.mem()>=.4 and dispatch.storage_ok()
assert shutil.disk_usage(project).free>=3000000000
assert python.is_file() and (suite/'vendor/mani_skill').is_dir()
assert not (queue/(ident+'.launch.json')).exists()
assert all(read_row['id']!=ident for read_row in map(json.loads,(queue/'queue.jsonl').read_text().splitlines()) if read_row)
assert not work.exists()
work.mkdir()
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
    for entry in archive:
        name=Path(entry.name)
        assert entry.isfile() and not name.is_absolute() and '..' not in name.parts
        output=work/name
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as stream:
            shutil.copyfileobj(archive.extractfile(entry),stream)
manifest=read(work/'SOURCE_MANIFEST.json')
assert set(manifest)=={str(p.relative_to(work)) for p in work.rglob('*') if p.is_file()}-{'SOURCE_MANIFEST.json'}
for file,digest in manifest.items():
    assert sha(work/file)==digest,file
assert set(file for file in manifest if file.endswith('.pt'))=={
    'inputs/placed_bank.pt','inputs/train_bank.pt','inputs/heldout_empty.pt'}
experiment=read(work/'EXPERIMENT.json')
assert experiment['initialization']=='random_model_empty_adam' and experiment['parent_checkpoint'] is None
assert sha(work/'stack_grasp_reward.py')==experiment['reward_sha256']
assert sha(work/'capture_credit.py')==experiment['capture_credit_sha256']
assert sha(work/'actor_box_routes.py')==experiment['actor_box_routes_sha256']
assert read(work/'inputs/PLACED_HOME_TARGETS.json')['bank_sha256']==sha(work/'inputs/placed_bank.pt')
cap=experiment['authorized_model_step_cap']
steps=experiment['batch']['planned_model_steps']
assert experiment['authorization']['authorized'] is True
assert cap==REALLOCATED_BUDGET and 0<steps<=cap and cap-steps<128*320
assert steps==experiment['batch']['rounds']*128*320
assert experiment['reward_reference_sha256']==sha(work/'reflong_grasp_reward.py')
assert experiment['batch']['max_optimizer_updates']==experiment['batch']['rounds']*16*8
experiment['id']=ident
dump(work/'EXPERIMENT.json',experiment)
cfg=read(work/'env_kwargs.json')
assets=suite/'resources'
for key in ('background_images_dir','greenscreen_overlay_path','table_texture_dir'):
    target=assets/Path(cfg[key]).name
    assert target.exists(),(key,target)
    cfg[key]=str(target)
assert (assets/'maniskill_data').is_dir()
dump(work/'env_kwargs.json',cfg)
order=read(work/'ORIGINAL_SCENE_ASSET_ORDER.json')
for field,root,extensions in (
        ('background',Path(cfg['background_images_dir']),{'.jpg','.jpeg','.png','.bmp','.webp'}),
        ('table',Path(cfg['table_texture_dir']),{'.jpg','.jpeg','.png'})):
    names={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.suffix.lower() in extensions}
    assert len(order[field])==len(names) and set(order[field])==names,field
art.mkdir()
dump(art/'BUDGET.json',dict(authorized_model_step_cap=cap,charged_model_steps=0,completed_model_steps=0,
                           completed_iterations=0,actual_optimizer_updates=0,attempts=[]))
dump(work/'TRAINING_QUALIFICATION.json',dict(passed=True,native_reset_qualified=False,
     runtime_native_report='artifacts/NATIVE_PREFLIGHT.json',inherited_dr_review_passed=True,
     training_memory_smoke_qualified=False,reference_bootstrap_reviewed=True,
     scope='Stack natural starts, terminal observation and native Pick grasp reward checks before random initialization.'))
for p in work.rglob('*.py'):
    compile(p.read_bytes(),str(p),'exec')
environment=dict(PYTHONPATH=':'.join(map(str,(work,work/'env/source',work/'env/scripts',suite/'vendor'))),
                 MS_ASSET_DIR=str(assets/'maniskill_data'),STACK_GRIPPER='abs',STACK_LIGHT='std',
                 STACK_LOG=str(art/'iterations.jsonl'),STACK_ABS_HOME_JOB_ID=ident,STACK_ABS_HOME_QUEUE_ROOT=str(queue),
                 STACK_ABS_HOME_PHASE='bounded_trial73',OURS_STOP_FILE=str(work/'stop_request.json'),
                 TMPDIR=str(work/'tmp'),XDG_CACHE_HOME=str(work/'cache'),TORCH_HOME=str(work/'cache/torch'),
                 CUDA_CACHE_PATH=str(work/'cache/cuda'),MPLCONFIGDIR=str(work/'cache/matplotlib'),
                 OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
for name in ('TMPDIR','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
    Path(environment[name]).mkdir(parents=True,exist_ok=True)
row=dict(id=ident,status='queued',hold_reason='',priority=30,priority_tier_requested=2,
         dependencies=[],preferred_gpu=0,allowed_gpus=[0,1],workdir=str(work),env=environment,
         command=[str(python),'-B','-u',str(work/'fresh_entry.py')],
         log=str(art/'train.log'),supervisor_log=str(art/'supervisor.log'),
         resume_checkpoint=str(art/'resume.pt'),guard_retry=False,automatic_retry=False,
         kind='bounded-training-trial',training_steps=steps,max_training_steps=steps,
         max_optimizer_updates=experiment['batch']['max_optimizer_updates'],max_runtime_seconds=129600,authorized_model_step_cap=cap,
         initial_charged_model_steps=0,model_step_ledger=str(art/'BUDGET.json'),
         authorization=dict(experiment['authorization'],authorized=True),
         measured_peak_mib=15936,validated_rebuilds=0,evaluation_peak_covered=False,
         measured_reference_scope='Original-host Stack 128-lane runtime with 320-control PPO batch measured 15,936 MiB.',
         transfer_manifest={str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file() and p.parent!=art})
report=subprocess.run([str(python),'-B',str(work/'preflight_reference.py')],
                      cwd=work, env=dict(__import__('os').environ,CUDA_VISIBLE_DEVICES='',TMPDIR=environment['TMPDIR']),
                      capture_output=True,text=True,check=True,timeout=90)
cpu=json.loads(report.stdout.strip().splitlines()[-1])
assert cpu['passed'] and cpu['hardware_or_simulation_steps']==0 and cpu['capture_credit'] and cpu['predicted_box_route'] and cpu['pick_reward_and_events']
dump(art/'CPU_REFERENCE_PREFLIGHT.json',cpu)
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    raw=(queue/'queue.jsonl').read_bytes()
    assert not raw or raw.endswith(b'\n')
    assert not any(json.loads(line)['id']==ident for line in raw.splitlines() if line.strip())
    pending=queue/(ident+'.tmp')
    pending.write_bytes(raw+(json.dumps(row)+'\n').encode())
    pending.replace(queue/'queue.jsonl')
print(json.dumps(dict(id=ident,status='queued',workdir=str(work),planned_training_steps=steps,
                      authorized_initial_cap=cap,parent_checkpoint=None,cpu_reference_preflight=cpu,reward_sha256=experiment['reward_sha256'])))





