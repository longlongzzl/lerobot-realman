from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tarfile

project=Path('/data4/py')
queue=project/'claude_queue'
suite=project/'baseline_validation_22'
assets=suite/'resources'
ident='eval_stack_close_alignment_2222_20261127_r1'
work=project/ident
art=work/'artifacts'
python=suite/'venv/bin/python'
assert not work.exists() and python.is_file()
assert not (queue/(ident+'.launch.json')).exists()
assert shutil.disk_usage(project).free>=3000000000
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as bundle:
    work.mkdir()
    for item in bundle:
        rel=Path(item.name)
        assert item.isfile() and not rel.is_absolute() and '..' not in rel.parts
        path=work/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as out:
            shutil.copyfileobj(bundle.extractfile(item),out)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((work/'REPLAY_MANIFEST.json').read_text())
assert set(manifest)=={str(p.relative_to(work)) for p in work.rglob('*') if p.is_file()}-{'REPLAY_MANIFEST.json'}
for name,digest in manifest.items():
    assert sha(work/name)==digest,name
def read(name):
    return json.loads((work/name).read_text())
def write(name,data):
    (work/name).write_text(json.dumps(data,indent=2)+'\n')
spec=read('AUDIT_SPEC.json')
assert spec['checkpoint_sha256']==sha(work/'input_checkpoint.pt') and spec['model_steps']==2998272
assert spec['seeds']==[41001,41007]
spec['id']=ident
write('AUDIT_SPEC.json',spec)
cfg=read('env_kwargs.json')
for key in ('background_images_dir','greenscreen_overlay_path','table_texture_dir'):
    dst=assets/Path(cfg[key]).name
    assert dst.exists(),dst
    cfg[key]=str(dst)
write('env_kwargs.json',cfg)
art.mkdir()
environment=dict(PYTHONPATH=':'.join(map(str,(work,work/'env/source',work/'env/scripts',suite/'vendor'))),
                 MS_ASSET_DIR=str(assets/'maniskill_data'),STACK_GRIPPER='abs',STACK_LIGHT='std',
                 STACK_LOG=str(art/'iterations.jsonl'),STACK_ABS_HOME_JOB_ID=ident,
                 STACK_ABS_HOME_QUEUE_ROOT=str(queue),OURS_STOP_FILE=str(work/'stop_request.json'),
                 TMPDIR=str(work/'tmp'),XDG_CACHE_HOME=str(work/'cache'),TORCH_HOME=str(work/'cache/torch'),
                 CUDA_CACHE_PATH=str(work/'cache/cuda'),MPLCONFIGDIR=str(work/'cache/matplotlib'),
                 OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
for name in ('TMPDIR','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):
    Path(environment[name]).mkdir(parents=True,exist_ok=True)
audit=work/'audit_open_gripper_native.py'
compile(audit.read_bytes(),str(audit),'exec')
row=dict(id=ident,status='queued',hold_reason='',dependencies=[],priority=30,priority_tier_requested=2,
         preferred_gpu=1,allowed_gpus=[0,1,2,3,4,5,6,7],measured_peak_mib=11000,validated_rebuilds=0,
         evaluation_peak_covered=False,guard_retry=False,automatic_retry=False,
         workdir=str(work),command=[str(python),'-B','-u',str(audit)],env=environment,
         log=str(art/'audit.log'),supervisor_log=str(art/'supervisor.log'),
         kind='authorized-evaluation',evaluation_contract='short-evaluation-v1',
         authorization=dict(authorized=True,max_episodes=128,evidence='User requested Stack and Tower grasp diagnosis before a fresh run'),
         training_steps=0,optimizer_steps=0,task='Stack',task_version=spec['task_version'],
         success_metric='Matched close intervention at natural Stack approach states',
         max_runtime_seconds=2400,evaluation_episodes=128,checkpoint=str(work/'input_checkpoint.pt'),
         checkpoint_sha256=spec['checkpoint_sha256'],evaluation_receipt=str(work/'evaluation_receipt.json'),
         transfer_manifest={str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file()})
sys.path.insert(0,str(queue))
if (queue/'short_eval_dispatch.py').is_file():
    from short_eval_dispatch import validate_row
    assert not validate_row(row),validate_row(row)
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    raw=(queue/'queue.jsonl').read_bytes()
    assert not raw or raw.endswith(b'\n')
    assert not any(json.loads(line)['id']==ident for line in raw.splitlines() if line.strip())
    next_path=queue/(ident+'.tmp')
    next_path.write_bytes(raw+(json.dumps(row)+'\n').encode())
    next_path.replace(queue/'queue.jsonl')
print(json.dumps(dict(id=ident,status='queued',workdir=str(work),episodes=128,seeds=spec['seeds'],checkpoint_sha256=spec['checkpoint_sha256'])))
