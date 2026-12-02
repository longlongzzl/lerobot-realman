from pathlib import Path
import ast, fcntl, hashlib, json, os, shutil, subprocess, sys, time
base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
sys.path.insert(0,str(queue))
import unified_dispatcher as scheduler
def read_rows():
    return [json.loads(line) for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()]
def job(name):
    return next(row for row in read_rows() if row['id']==name)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def replace_once(source, old, new):
    if source.count(old)!=1: raise ValueError('Cannot identify unique source: '+old[:140])
    return source.replace(old,new)
def write_py(name,source):
    ast.parse(source)
    (root/name).write_text(source,encoding='utf-8')
def copy_files(names):
    for name in names: shutil.copyfile(lift/name,root/name)
def setup(name):
    global root,ident
    root=base/name
    ident='ours_'+name
    present=next((r for r in read_rows() if r['id']==ident),None)
    if present:
        assert Path(present['workdir'])==root
        print(json.dumps(dict(id=ident,status=present['status'],steps=present['model_training_cap'],existing=True)))
        sys.exit(0)
    root.mkdir(exist_ok=True)
    owner=root/'STAGE_OWNER'
    if owner.exists():
        assert owner.read_text()==ident and not (root/'train.log').exists()
    else:
        assert not any(root.iterdir())
        owner.write_text(ident)
    for name in ('tmp','cache','manifest'): (root/name).mkdir(exist_ok=True)
def runtime_copy(src):
    if not (root/'runtime').exists(): shutil.copytree(src/'runtime',root/'runtime',symlinks=True)
    files=[p.relative_to(src) for p in (src/'runtime').rglob('*.py') if p.is_file()]
    assert len(files)>500 and all(sha(src/p)==sha(root/p) for p in files)
def arguments(template,steps,freq,phase):
    command=[v.replace(template['workdir'],str(root)).replace(template['id'],ident) for v in template['command']]
    args={'--ppo.total_timesteps':str(steps),'--ppo.eval-freq':str(freq),'--ppo.exp-name':ident}
    for k,v in args.items():
        idx=[i for i,s in enumerate(command) if s.startswith(k+'=')]
        assert len(idx)==1
        command[idx[0]]=k+'='+v
    env={k:v.replace(template['workdir'],str(root)) for k,v in template['env'].items()}
    env.update(FLEET_PHASE=phase,FLEET_EVAL_FREQ=str(freq),PYTHONDONTWRITEBYTECODE='1')
    return command,env
def cpu_preflight(code):
    rs=subprocess.run([command[0],'-B','-c',code],cwd=str(root),env=dict(list(os.environ.items())+list(env.items())+[('CUDA_VISIBLE_DEVICES',''),('OMP_NUM_THREADS','1')]),stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=120)
    (root/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(rc=rs.returncode,out=rs.stdout[-2500:],stderr=rs.stderr[-2300:]),indent=2))
    if rs.returncode:raise ValueError(rs.stderr[-2500:])
    return rs.stdout.splitlines()[-1]
def register(template,steps,freq,heldout,scratch,note,checks):
    evidence='ours_pick_reflong_full_hold_7009_20261125_r1' if scratch else liftjob['id']
    evidence_job=job(evidence)
    peak=evidence_job.get('observed_peak_mib') or evidence_job['measured_peak_mib']
    roll=128*320
    assert steps%roll==0 and '--ppo.total_timesteps='+str(steps) in command and '--ppo.num_envs=128' in command
    iters=steps//roll
    eval_n=((iters-1)//freq+1+heldout)*32*320
    keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','validated_rebuilds','evaluation_peak_covered','parallel_envs','num_steps','num_minibatches','guard_retry','automatic_retry')
    pinned={str(p.relative_to(root)):sha(p) for p in list(root.iterdir())+list((root/'runtime').rglob('*.py')) if p.is_file()}
    row={k:template[k] for k in keys}
    row.update(id=ident,status='queued',task=note,task_version=root.name,dependencies=[],allowed_gpus=[0,1],preferred_gpu=0 if scratch else 1,
        require_empty_gpu=True,command=command,env=env,workdir=str(root),log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),transfer_manifest=pinned,
        resume_checkpoint=str(root/'unused.pt'),released_at=time.time(),measured_peak_mib=peak,reference_peak_evidence=evidence,
        no_resume_from_foreign_checkpoint=scratch,continuous_single_task=True,original_budget_steps=steps,model_training_cap=steps,segment_training_steps=steps,model_total_iterations=iters,
        short_total_evaluation_lane_controls=eval_n,output_ceiling_bytes=3*1024**3,max_runtime_seconds=72*3600 if scratch else 12*3600,current_training_peak_pending=True)
    assert scheduler.verified(row) and scheduler.new_budget(row)
    with (queue/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=read_rows()
        assert not any(r['id']==ident for r in records)
        scheduler.save_queue(records+[row])
    print(json.dumps(dict(id=ident,status='queued',workdir=str(root),segment_steps=steps,training_iterations=iters,eval_controls=eval_n,command=command,checks=checks,recipe=json.loads((root/'LONG_PLAN.json').read_text())),ensure_ascii=True))
liftjob=job('ours_pick_home_liftshare_7009_20261201_r1')
lift=Path(liftjob['workdir'])
native=job('ours_pick_episode_home_step_progress_7009_20261130_r1')
native_root=Path(native['workdir'])
common_files=['task.py','train.py','grasp_only.py','parent_v35.py','env_config.json','benchmark_trace.py','reflong_retry_tracker.py','reflong_grasp_reward.py','pick_carry_home_reward.py','dense_episode_home.py','home_budget_reward.py']
assert sha(lift/'task.py')=='392ea479b3f94cfbbf65c16a270e5d144bd7243a786ee6171485e3f26ab6b0f6'
assert sha(lift/'home_budget_reward.py')=='e61930108788b411005ee5f34f05ca6678adb342da488da032d4920fa8fa4841'

CHECK="from pathlib import Path\nimport hashlib,json,torch\nimport task\nfrom install_reward import self_test\nself_test(Path('/myhome/lpy/claude_exp_queue_20261027/pick_dense_home_decay1_finetune_7009_20261201_r1'))\np=Path('parent_model.pt')\nplan=json.loads(Path('FINETUNE_PLAN.json').read_text())\nassert hashlib.sha256(p.read_bytes()).hexdigest()==plan['parent_sha256']\nweights=torch.load(p,map_location='cpu',weights_only=True)\nassert len(weights)>10 and all(not v.is_floating_point() or torch.isfinite(v).all() for v in weights.values())\nassert task.REWARD=='reflong_full_hold' and task.CONTROL=='absolute' and not torch.cuda.is_initialized()\nprint('PASS original liftshare production CPU tests and final parent SHA; '+str(len(weights))+' state entries')"
result_path=queue/(liftjob['id']+'.result.json')
result=json.loads(result_path.read_text()) if result_path.exists() else {}
if not ((liftjob['status']=='completed' and liftjob.get('exit_code')==0) or (result.get('status')=='completed' and result.get('exit_code')==0)):
    print(json.dumps(dict(waiting_for_parent=True,status=liftjob['status'])))
    sys.exit(0)
setup('pick_liftshare_continue_10m_7009_20261201_r1')
init=json.loads((lift/'FINETUNE_INITIALIZATION.json').read_text())
assert init['checkpoint_sha256']=='8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'
updates=[json.loads(l) for l in (lift/'PPO_UPDATES.jsonl').read_text().splitlines() if l.endswith('}')]
assert len(updates)==50 and updates[-1]['step']==2048000
artifacts=list(lift.glob('runs/*/final_ckpt.pt'))
assert len(artifacts)==1
parent=artifacts[0]
copy_files(common_files+['install_reward.py'])
runtime_copy(lift)
shutil.copyfile(parent,root/'parent_model.pt')
digest=sha(root/'parent_model.pt')
assert digest==sha(parent) and digest!=init['checkpoint_sha256']
for n in common_files: assert sha(lift/n)==sha(root/n)
total=245*40960
steps=total-updates[-1]['step']
plan=dict(parent_sha256=digest,parent_path=str(parent),parent_id=liftjob['id'],parent_steps_in_liftshare=updates[-1]['step'],new_ppo_steps=steps,total_liftshare_steps=total,lr=.00002,fixed_eval_every_steps=5*40960,optimizer='new Adam: original terminal checkpoint stores model only',reward_sha=sha(root/'task.py'),ppo_sha=sha(root/'runtime/lerobot_sim2real/rl/ppo_rgb.py'),seed=1)
(root/'LONG_PLAN.json').write_text(json.dumps(plan,indent=2))
(root/'FINETUNE_PLAN.json').write_text(json.dumps(plan,indent=2))
command,env=arguments(liftjob,steps,5,'finetune_dense_home')
assert '--ppo.learning-rate=0.00002' in command and [v for v in command if v.startswith('--ppo.checkpoint')]==['--ppo.checkpoint='+str(root/'parent_model.pt')]
checks=cpu_preflight(CHECK)
register(liftjob,steps,5,3,False,'PickCube liftshare continuation to cumulative 10M from final 50-update policy',checks)