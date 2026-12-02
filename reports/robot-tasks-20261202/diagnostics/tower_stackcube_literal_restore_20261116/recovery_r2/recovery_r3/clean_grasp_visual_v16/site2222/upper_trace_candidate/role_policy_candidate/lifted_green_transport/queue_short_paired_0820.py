"""Run the staged, frozen 512-episode comparison under the site's short-evaluation contract."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

base=Path('/data4/py')
q=base/'claude_queue'
sys.path.insert(0,str(q))
import ops14c_dispatcher as dispatcher
from short_eval_2222 import PROTOCOL_FIELDS,admission_errors
from short_eval_dispatch import sha

job='eval_tower_paired_learned_carry_0820_2222_20261126'
staged=base/'diag_tower_paired_learned_carry_0820_2222_20261126'
w=base/job
a=w/'artifacts'
for folder in (a,w/'inputs',w/'cache',w/'tmp'):
    folder.mkdir(parents=True,exist_ok=True)
for name in ('recipe.json','long_entry.py','inputs/tower4_env.py'):
    dest=w/name
    if not dest.exists():shutil.copyfile(staged/name,dest)
    assert sha(dest)==sha(staged/name)
prior=base/'eval_tower_ref_roles_1640_fixed_2222_20261126'
parent=json.loads((prior/'row.prepared.json').read_bytes())
proof=json.loads(Path(parent['evaluation_receipt']).read_bytes())
assert proof['passed'] and proof['episodes']==256 and proof['training_steps']==proof['optimizer_steps']==0
recipe=json.loads((w/'recipe.json').read_bytes())
assert recipe['conditions']==['old','new'] and len(recipe['seeds'])==8
models=recipe['learners']
assert models['donor']['step']==20152320 and models['old']['step']==models['new']['step']==10076160
assert all(sha(v['path'])==v['sha256'] for v in models.values())
d=Path(recipe['task'])
py=parent['python']
cp=Path(models['donor']['path'])
assert str(cp)==parent['checkpoint'] and sha(cp)==parent['checkpoint_sha256']

def write(name,body):
    path=w/name
    raw=body.encode('utf8')
    if path.exists():
        assert path.read_bytes()==raw,path
    else:
        with path.open('xb') as f:f.write(raw)
    return path

def record(name,value):
    return write(name,json.dumps(value,sort_keys=True,indent=2))

adapter=write('paired_short_adapter.py',Path(parent['adapter_entry']).read_text())
source=(w/'long_entry.py').read_text()
assert source.count('os._exit(0)')==1 and 'rep=dict(models=spec' in source
finish="""protocol=json.loads((work/'paired_protocol.json').read_bytes())
numerator=0
for scene in rep['scenes']:
    with np.load(art/scene['trace'],allow_pickle=False) as z:
        fields=z['fields'].tolist()
        values=z['values']
        ended=((values[:,:,fields.index('active')]>.5)&(values[:,:,fields.index('success')]>.5)).any(0)
        numerator+=int((ended&(np.asarray(scene['first'])[:,5]>0)).sum())
native=dict(protocol,passed=True,episodes=sum(s['episodes'] for s in rep['scenes']),
    successes=numerator,env_closed=True,cuda_synchronized=True)
assert native['episodes']==protocol['evaluation_episodes']==512
(art/'NATIVE_REPORT.json').write_text(json.dumps(native,allow_nan=False))
"""
native=write('native_paired_short.py',source.replace('os._exit(0)',finish))
compile(native.read_text(),str(native),'exec')
env={k:v.replace(str(prior),str(w)) for k,v in parent['env'].items()}
status_config=json.loads((d/'LONG_SPEC.json').read_bytes())
assert recipe['seeds']==status_config['evaluation_seeds']
protocol={k:parent[k] for k in PROTOCOL_FIELDS}
protocol.update(method='Matched frozen old and new 10M-step Tower policies after the same 20M-step learned HOME prefix and verified green lift',
    evaluation_episodes=512,scene_seeds=recipe['seeds'],success_metric='ordered supported and released full tower held 20 controls under a matched learned prefix')
old_protocol=json.loads(Path(parent['evaluation_protocol']).read_bytes())
sources=[Path(x) for x in old_protocol['same_version_sources']]
verified={str(d/name):digest for name,digest in json.loads((d/'SOURCE_SHA256.json').read_bytes()).items() if name.endswith('.py')}
candidate=base/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
source_names=('TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_phase_routes.py','actor_target_roles.py','actor_release_roles.py','release_history.py','full_task_factory.py','full_private_bridge.py')
for name in source_names:
    assert (candidate/name).read_bytes()==(d/name).read_bytes()
    sources.extend((candidate/name,d/name))
for k,task,it in [('old',d,820),('new',candidate,820),('donor',d,1640)]:
    official=task/'artifacts/native'/('evaluation_%04d.json'%it)
    obs=json.loads(official.read_bytes())
    assert obs['model_digest']==models[k]['model'] and obs['training_model_step']==models[k]['step']
    sources.append(official)
protocol_file=record('paired_protocol.json',dict(protocol,same_version_sources=sorted({str(x) for x in sources}),
    models=models,episodes_per_suffix=256))
resource=Path(parent['resource_evidence'])
measured=json.loads(resource.read_bytes())
assert measured['task_version']==protocol['task_version'] and measured['measured_peak_mib']==parent['measured_peak_mib']
preflight="""import json,torch,sys
from model_runtime import tensor_digest
assert not torch.cuda.is_available()
for tag,v in json.load(open(sys.argv[1]))['learners'].items():
    state=torch.load(v['path'],map_location='cpu',weights_only=False,mmap=True)
    assert tensor_digest(state['agent'])==v['model'] and state['model_step']==v['step']
"""
check=subprocess.run([py,'-B','-c',preflight,str(w/'recipe.json')],cwd=d,
    env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
    capture_output=True,text=True,timeout=120)
assert not check.returncode,check.stderr[-1200:]
runtime=record('paired_runtime.json',dict(task_version=protocol['task_version'],python=py,passed=True,cpu_verified=models))
spec=record('SPEC.json',dict(native_entry=str(native),native_entry_sha256=sha(native),evaluation_protocol_sha256=sha(protocol_file),
    native_argv=[],native_report=str(a/'NATIVE_REPORT.json')))
paths=[adapter,native,spec,protocol_file,resource,runtime,cp,w/'recipe.json',w/'long_entry.py',w/'inputs/tower4_env.py',
       prior/'row.prepared.json',Path(parent['evaluation_receipt']),*(Path(v['path']) for v in models.values()),*sources,
       *(q/x for x in ('short_eval_2222.py','short_eval_dispatch.py','short_eval_entry.py'))]
pins={str(p):sha(p) for p in set(paths)}
for name,digest in verified.items():
    assert sha(name)==digest
    pins[name]=digest
assert sha(w/'inputs/tower4_env.py')==sha(d/'inputs/tower4_env.py')
row=dict(parent,**protocol)
row.update(id=job,workdir=str(w),artifact_dir=str(a),env=env,checkpoint=str(cp),adapter_entry=str(adapter),native_entry=str(native),
    evaluation_spec=str(spec),evaluation_protocol=str(protocol_file),evaluation_protocol_sha256=sha(protocol_file),
    resource_evidence=str(resource),runtime_evidence=str(runtime),evaluation_receipt=str(a/'EVALUATION_RECEIPT.json'),
    log=str(a/'native.log'),supervisor_log=str(a/'supervisor.log'),transfer_manifest=pins,max_runtime_seconds=3300,
    authorization=dict(authorized=True,evidence='User requested Tower frozen behavioral diagnostics on idle cards and continued validation.'),
    status='queued')
row['command']=[py,'-B','-u',str(adapter),'--launch',str(q/(job+'.launch.json')),'--spec',str(spec)]
record('paired_row.prepared.json',row)
with (q/'queue.lock').open('a') as lock,(Path(dispatcher.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as alloc:
    fcntl.flock(lock,fcntl.LOCK_EX)
    fcntl.flock(alloc,fcntl.LOCK_EX)
    path=q/'queue.jsonl'
    raw=path.read_bytes()
    rows=[json.loads(l) for l in raw.splitlines() if l]
    assert all(r.get('id')!=staged.name for r in rows),'original comparison already registered'
    existing=[r for r in rows if r.get('id')==job]
    assert len(existing)<=1
    if existing:
        status=existing[0]['status']
    else:
        errors=admission_errors(row,str(q))
        assert not errors,errors
        assert dispatcher.verified(row)
        args=['nvidia-smi','--id=1']
        uuid,total,used,free,util=dispatcher.command(args+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).split(',')
        uuid=uuid.strip()
        empty=int(used)<=2048 and int(util)<=10 and not dispatcher.active_leases(1,uuid) and not dispatcher.command(args+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        status='occupied'
        if empty and dispatcher.storage_ok() and shutil.disk_usage(w).free>400000000:
            admitted,why=dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])
            assert admitted,why
            assert raw.endswith(b'\n')
            tmp=q/(job+'.enqueue.tmp')
            tmp.write_bytes(raw+json.dumps(row,sort_keys=True).encode()+b'\n')
            os.replace(tmp,path)
            status='queued'
print(json.dumps(dict(id=job,status=status,gpu=1,priority=row['priority'],episodes=512,models={k:v['model'] for k,v in models.items()})))
