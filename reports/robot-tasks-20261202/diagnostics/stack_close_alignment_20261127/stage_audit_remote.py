"""Stage an eval-only audit using the exact final scratch checkpoint."""
import base64
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

project=Path('/home/lpy/claude_exp_queue_20261027')
queue=project/'claude_queue'
parent_id='stack_episode_home_train_22_20261126_r1'
ident='eval_stack_close_alignment_22_20261127_r1'
work=project/ident
art=work/'artifacts'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')

rows=[json.loads(line) for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()]
parent=next(row for row in rows if row['id']==parent_id)
result=read(queue/(parent_id+'.result.json'))
assert parent['status']==result['status']=='completed' and result['exit_code']==0
assert read(Path(parent['lease']))['status']=='idle'
assert not Path('/proc',str(result['worker_pid'])).exists()
source=Path(parent['workdir'])
assert source==project/parent_id
expected=read(source/'artifacts/resume.pt.json')
assert expected['step']==2998272 and expected['iteration']==244
assert expected['sha256']=='fe8c23871874c482d0f4b8e51627051e3b377a5fa14215735ee8882ee33379fd'
assert read(source/'artifacts/FINAL_EVALUATION.json')['checkpoint']==expected
assert read(source/'artifacts/HOST_DR_REBUILD_AUDIT.json')['passed']
check=importlib.util.spec_from_file_location('audit_queue_readonly',queue/'unified_dispatcher.py')
dispatch=importlib.util.module_from_spec(check)
check.loader.exec_module(dispatch)
assert dispatch.storage_ok() and dispatch.mem()>=.4
assert shutil.disk_usage(project).free>=3000000000
assert not work.exists() and not any(row['id']==ident for row in rows)
work.mkdir()
keep={'stack_grasp_reward.py','task_patch.py','runtime_install.py','terminal_telemetry.py',
      'resume_scene_asset_order.py','ORIGINAL_SCENE_ASSET_ORDER.json','trainer_parent.py',
      'gpu_query_a4_reference.py','background_cache.py','eval_trial_outcomes.py','env_kwargs.json',
      'action_domain.py','episode_home.py','lift_geometry.py',
      'inputs/heldout_empty.pt','HELDOUT_EMPTY_BANK.json'}
assert keep<=set(parent['transfer_manifest'])
for name,digest in parent['transfer_manifest'].items():
    if name not in keep and not name.startswith('env/'):
        continue
    rel=Path(name)
    assert not rel.is_absolute() and '..' not in rel.parts
    assert sha(source/rel)==digest,rel
    dest=work/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/rel,dest)
checkpoint=work/'input_checkpoint.pt'
shutil.copyfile(source/'artifacts/resume.pt',checkpoint)
assert sha(checkpoint)==expected['sha256']
empty=read(work/'HELDOUT_EMPTY_BANK.json')['heldout_empty_sha256']
assert sha(work/'inputs/heldout_empty.pt')==empty
audit=work/'audit_open_gripper_native.py'
audit.write_bytes(base64.b64decode(EVAL_CODE))
compile(audit.read_bytes(),str(audit),'exec')
final_rows=read(source/'artifacts/FINAL_EVALUATION.json')['per_seed']
seeds=[row['seed'] for row in sorted((r for r in final_rows if r['mode']=='normal'), key=lambda r:r['counts']['capture_controls'], reverse=True)[:2]]
spec=dict(id=ident,source_job=parent_id,task_version='RM75StackTowerGraspEpisodeHome-v1',seeds=seeds,
          checkpoint_sha256=expected['sha256'],model_steps=expected['step'],
          empty_bank_sha256=empty,episodes=128,training_steps=0,optimizer_steps=0)
dump(work/'AUDIT_SPEC.json',spec)
art.mkdir()
env={k:v.replace(str(source),str(work)).replace(parent_id,ident) for k,v in parent['env'].items()}
env.pop('STACK_ABS_HOME_PHASE',None)
for name in ('TMPDIR','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
    Path(env[name]).mkdir(parents=True,exist_ok=True)
python=parent['command'][0]
row=dict(id=ident,status='queued',hold_reason='',dependencies=[],priority=30,priority_tier_requested=2,
         preferred_gpu=0,allowed_gpus=[0,1],measured_peak_mib=11000,validated_rebuilds=0,
         evaluation_peak_covered=False,guard_retry=False,automatic_retry=False,
         workdir=str(work),command=[python,'-B','-u',str(audit)],env=env,
         log=str(art/'audit.log'),supervisor_log=str(art/'supervisor.log'),
         kind='authorized-evaluation',evaluation_contract='short-evaluation-v1',
         authorization=dict(authorized=True,max_episodes=128,evidence='User asked to continue investigating the failed grasp'),
         training_steps=0,optimizer_steps=0,task='Stack',task_version=spec['task_version'],
         success_metric='Compare frozen-policy grasp geometry and one timed close intervention',
         max_runtime_seconds=2400,evaluation_episodes=128,checkpoint=str(checkpoint),checkpoint_sha256=expected['sha256'],
         evaluation_receipt=str(work/'evaluation_receipt.json'),
         transfer_manifest={str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file()})
sys.path.insert(0,str(queue))
if (queue/'short_eval_dispatch.py').is_file():
    from short_eval_dispatch import validate_row
    assert not validate_row(row), validate_row(row)
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    raw=(queue/'queue.jsonl').read_bytes()
    assert not raw or raw.endswith(b'\n')
    assert not any(json.loads(line)['id']==ident for line in raw.splitlines() if line.strip())
    pending=queue/(ident+'.tmp')
    pending.write_bytes(raw+(json.dumps(row)+'\n').encode())
    pending.replace(queue/'queue.jsonl')
print(json.dumps(dict(spec,status='queued',workdir=str(work))))

