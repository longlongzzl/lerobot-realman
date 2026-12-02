from pathlib import Path
import json, hashlib, sys, fcntl, os, shutil, time, subprocess
base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
sys.path.insert(0,str(queue))
import unified_dispatcher as scheduler
def records():return [json.loads(x) for x in (queue/'queue.jsonl').read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
jobs={j['id']:j for j in records()}
ref=jobs['ours_pick_signed2_from_liftshare10m_3m_7009_20261202_r1']
source=Path(ref['workdir'])
root=base/'pick_signed2_parent_cross_7009_20261202_r1'
job='ours_'+root.name
if job in jobs:
 print(json.dumps(dict(id=job,status=jobs[job]['status'])));sys.exit(0)
assert ref['status']=='completed' and ref['exit_code']==0 and scheduler.storage_ok()
parent=base/'pick_signed_parent_inputs_20261202/esigned8_a317a919.pt'
digest=sha(parent)
assert digest=='a317a9196f614e472a81773489cdb37d78d595914247ea18dcc552f7b9d0170b'
root.mkdir(exist_ok=True)
if any(root.iterdir()):assert (root/'STAGE_OWNER').read_text()==job and not (root/'train.log').exists()
(root/'STAGE_OWNER').write_text(job)
for n in ('tmp','cache','manifest'):(root/n).mkdir(exist_ok=True)
for name in list(source.glob('*.py'))+[source/'env_config.json']:shutil.copyfile(name,root/name.name)
if not (root/'runtime').exists():shutil.copytree(source/'runtime',root/'runtime',symlinks=True)
shutil.copyfile(parent,root/'parent_model.pt')
assert sha(root/'parent_model.pt')==digest
plan=json.loads((source/'FINETUNE_PLAN.json').read_text())
plan.update(parent_sha256=digest,parent_path=str(parent),parent_description='historical signed8 terminal weights',control=ref['id'],comparison='all training files, reward, seed, schedule and action controller identical to modern parent run; substitute complete historical parent')
if 'parent_model.pt' in plan.get('historical_sha',{}):plan['historical_sha']['parent_model.pt']=digest
for n in ('FINETUNE_PLAN.json','LONG_PLAN.json'):(root/n).write_text(json.dumps(plan,indent=2))
def relabel(v):return v.replace(str(source),str(root)).replace(ref['id'],job)
cmd=[relabel(v) for v in ref['command']]
env={k:relabel(v) for k,v in ref['env'].items()}
assert '--ppo.total_timesteps=3072000' in cmd and '--ppo.learning-rate=0.00002' in cmd and '--ppo.checkpoint='+str(root/'parent_model.pt') in cmd
cpu="import torch,runpy;runpy.run_path('test_signed_archive.py');a=torch.load('parent_model.pt',map_location='cpu',weights_only=True);b=torch.load("+repr(str(source/'parent_model.pt'))+",map_location='cpu',weights_only=True);assert a.keys()==b.keys() and all(a[k].shape==b[k].shape and (not a[k].is_floating_point() or torch.isfinite(a[k]).all()) for k in a);print('compatible',len(a))"
check=subprocess.run([cmd[0],'-B','-c',cpu],cwd=str(root),env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')),stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
assert check.returncode==0,check.stderr[-2000:]
(root/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(status='pass',details=check.stdout)))
pins={str(p.relative_to(root)):sha(p) for p in list(root.iterdir())+list((root/'runtime').rglob('*.py')) if p.is_file()}
same=[n for n in pins if n.endswith('.py') or n=='env_config.json']
assert all(pins[n]==ref['transfer_manifest'][n] for n in same) and len(same)>500
keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','validated_rebuilds','evaluation_peak_covered','parallel_envs','num_steps','num_minibatches','guard_retry','automatic_retry','original_budget_steps','model_training_cap','segment_training_steps','model_total_iterations','short_total_evaluation_lane_controls','output_ceiling_bytes','max_runtime_seconds','current_training_peak_pending','continuous_single_task','no_resume_from_foreign_checkpoint')
row={k:ref[k] for k in keys}
row.update(id=job,status='queued',task='Pick stage 2 same-runtime old parent crossover',task_version=root.name,dependencies=[],allowed_gpus=[1],preferred_gpu=1,require_empty_gpu=True,command=cmd,env=env,workdir=str(root),log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),transfer_manifest=pins,resume_checkpoint=str(root/'unused.pt'),released_at=time.time(),measured_peak_mib=ref['observed_peak_mib'],reference_peak_evidence=ref['id'])
assert scheduler.verified(row) and scheduler.new_budget(row)
with (queue/'queue.lock').open('a') as handle:
 fcntl.flock(handle,fcntl.LOCK_EX);items=records();assert not any(j['id']==job for j in items);scheduler.save_queue(items+[row])
print(json.dumps(dict(job=job,state='queued',parent=digest,control=ref['id'],identical_python_and_config_count=len(same),budget=row['model_training_cap'],cpu=check.stdout.strip())))
