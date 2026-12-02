from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys

q=Path('/data4/py/claude_queue')
sys.path.insert(0,str(q))
import ops14c_dispatcher as dispatcher
from short_eval_2222 import admission_errors

ident='eval_stack_close_alignment_2222_20261127_r1'
work=q.parent/ident
art=work/'artifacts'
table=q/'queue.jsonl'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')
    return path
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[json.loads(line) for line in table.read_text().splitlines() if line.strip()]
    row=next(r for r in rows if r['id']==ident)
    assert row['status']=='queued' and not (q/(ident+'.launch.json')).exists()
    assert not (art/'NATIVE_REPORT.json').exists()
    checkpoint=Path(row['checkpoint'])
    source_report=json.loads((work/'AUDIT_SPEC.json').read_text())
    assert sha(checkpoint)==source_report['checkpoint_sha256'] and source_report['model_steps']==parent_receipt['steps']
    py=row['command'][0]
    native=Path(row['command'][-1])
    assert native==work/'audit_open_gripper_native.py'
    native_text=native.read_text()
    assert native_text.count('    os._exit(code)')==1
    native_text=native_text.replace('    os._exit(code)','    if code:\n        raise SystemExit(code)')
    anchor="    json_file(ROOT/'evaluation_receipt.json',receipt)"
    assert native_text.count(anchor)==1
    native_text=native_text.replace(anchor,"""    protocol = json.loads((ROOT/'PROTOCOL.json').read_text())
    json_file(ART/'NATIVE_REPORT.json', dict(
        protocol, passed=True, episodes=report['episodes'], env_closed=True, cuda_synchronized=True,
        successes=sum(r['bilateral_5'] for r in records)))""")
    compile(native_text,str(native),'exec')
    native.write_text(native_text)
    adapter=work/'adapter.py'
    code=adapter_code.replace("row['gpu']==1","row['gpu'] in row['allowed_gpus']")
    compile(code,str(adapter),'exec')
    adapter.write_text(code)
    sources=[work/name for name in ('runtime_install.py','task_patch.py','stack_grasp_reward.py','action_domain.py','env_kwargs.json')]
    protocol=dict(task='Stack',task_version=row['task_version'],
        method='Frozen deterministic Stack, same start with and without one timed absolute close',
        seed=20261125,checkpoint_sha256=row['checkpoint_sha256'],evaluation_episodes=128,max_episode_steps=320,
        scene_seeds=source_report['seeds'],deterministic=True,success_metric='five consecutive clean bilateral grasp steps',
        training_steps=0,optimizer_steps=0)
    pfile=save(work/'PROTOCOL.json',dict(protocol,same_version_sources=[str(p) for p in sources]))
    parent=save(work/'PARENT_RESOURCE.json',parent_receipt)
    peak=parent_receipt['result']['observed_peak_mib']
    assert parent_receipt['result']['exit_code']==0 and peak==14556
    resource=save(work/'RESOURCE.json',dict(task_version=row['task_version'],measured_peak_mib=peak,source=str(parent)))
    env=dict(row['env'])
    env['PYTHONPATH']=str(q)+':'+env['PYTHONPATH']
    check="""import json,sys,torch
from action_domain import stable_agent_class
from mani_skill.vector.wrappers import gymnasium
weights=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert weights['step']==2998272 and weights['iteration']==244 and not torch.cuda.is_initialized()
assert any('parametrizations.actor_logstd' in k for k in weights['agent'])
print(json.dumps(dict(passed=True,step=weights['step'],cuda_initialized=False)))"""
    trial=subprocess.run([py,'-B','-c',check,str(checkpoint)],cwd=work,
              env=dict(os.environ,**{**env,'CUDA_VISIBLE_DEVICES':''}),
              capture_output=True,text=True,timeout=90)
    assert trial.returncode==0,trial.stderr[-2200:]
    runtime=save(work/'RUNTIME.json',dict(task_version=row['task_version'],python=py,passed=True,
                                         cpu=json.loads(trial.stdout.strip().splitlines()[-1])))
    spec=save(work/'SPEC.json',dict(native_entry=str(native),native_entry_sha256=sha(native),
                evaluation_protocol_sha256=sha(pfile),native_argv=[],native_report=str(art/'NATIVE_REPORT.json')))
    pins={str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file() and art not in p.parents}
    for name in ('short_eval_2222.py','short_eval_dispatch.py','short_eval_entry.py'):
        pins[str(q/name)]=sha(q/name)
    row.update(protocol,queue_root=str(q),artifact_dir=str(art),scheduler_contract='ops14c-short-evaluation-v1',
               training_job=False,require_empty_gpu=True,guard_retry=True,automatic_retry=False,
               python=py,adapter_entry=str(adapter),native_entry=str(native),evaluation_spec=str(spec),
               evaluation_protocol=str(pfile),evaluation_protocol_sha256=sha(pfile),
               resource_evidence=str(resource),runtime_evidence=str(runtime),measured_peak_mib=peak,
               evaluation_receipt=str(art/'EVALUATION_RECEIPT.json'),output_ceiling_bytes=120000000,
               transfer_manifest=pins,env=env)
    row['command']=[py,'-B','-u',str(adapter),'--launch',str(q/(ident+'.launch.json')),'--spec',str(spec)]
    why=admission_errors(row,str(q))
    assert not why,why
    assert dispatcher.verified(row)
    pending=q/(ident+'.bound.tmp')
    pending.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    pending.replace(table)
print(json.dumps(dict(id=ident,status='queued',fully_bound=True,resource_peak_mib=peak,optimizer_steps=0)))
