from pathlib import Path
import fcntl,hashlib,json,os,shutil,subprocess,sys,time
out=Path('/data-training/zz/claude_robot_rl/out')
parent=out/'drawer_h3c_rounded_train_20261201_r2'
root=out/'drawer_h3c_rounded_continue_50m_20261202_r1'
queue=out/'dispatcher_ops16'
sys.path.insert(0,str(queue))
import unified_dispatcher as dispatcher
def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2))
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def atomic(path,data):
    tmp=path.with_name('.drawer_50m_'+str(os.getpid())+'_'+path.name)
    with tmp.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def change(file,a,b):
    p=root/file;s=p.read_text();assert s.count(a)==1,(file,a);p.write_text(s.replace(a,b))
rows=list(map(json.loads,(queue/'queue.jsonl').read_text().splitlines()))
old=next(x for x in rows if x['id']==parent.name)
assert not any(x['id']==root.name for x in rows)
assert dispatcher.verified(old)
assert old['status'] in ('running','completed')
root.mkdir(exist_ok=True)
assert not (root/'STARTED.json').exists()
manifest=json.loads((parent/'SOURCE_MANIFEST.json').read_text())
for name,h in manifest.items():
    source=parent/name
    assert digest(source)==h
    dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)
(root/'tmp').mkdir(exist_ok=True);(root/'cache').mkdir(exist_ok=True)
(root/'wait_parent.py').write_text(WATCH)
cap=50_000_000
batch=128*160
end=cap//batch
offset=640
extra=(end-offset)*batch
c=json.loads((parent/'RUN_CONTRACT.json').read_text())
assert c['training_cap_per_arm']==offset*batch and c['checkpoint'] is None
c.update(job=root.name,parent_job=parent.name,training_cap_per_arm=extra,resume_iteration=offset,
         authorized_total_steps=cap,planned_total_steps=end*batch,final_iteration=end,
         random_initialization=False,checkpoint=str(root/'parent_final.pt'),
         checkpoint_binding='PARENT_BOUND.json',optimizer_restored=False)
dump(root/'RUN_CONTRACT.json',c)
env={k:v.replace(str(parent),str(root)) for k,v in old['env'].items()};dump(root/'RUNTIME_ENV.json',env)
change('fresh.py',"contract['checkpoint_sha256']","read('PARENT_BOUND.json')['sha256']")
change('fresh.py',"==read('RUN_CONTRACT.json')['checkpoint_sha256']","==read('PARENT_BOUND.json')['sha256']")
change('fresh.py','total_timesteps=128*160*2048','total_timesteps=128*160*'+str(end))
# Preserve the existing alpha schedule on the original 2048-round clock, including saturation after it ends.
s=(root/'drawer_ppo_impl_v24.py').read_text().splitlines(keepends=True)
changed=0
for i,line in enumerate(s):
    if 'args.num_iterations' in line and ('args.alpha' in line or 'args.end_alpha' in line):
        s[i]=line.replace('args.num_iterations','2048');changed+=1
assert changed==3
(root/'drawer_ppo_impl_v24.py').write_text(''.join(s))
py=out.parent/'envs/maniskill3/bin/python'
pre="""import dis,sys,torch
import fresh,h3c_train
from physical import read
c=read('RUN_CONTRACT.json')
a=fresh.make_args()
batch=a.num_envs*a.num_steps
end=a.total_timesteps//batch
assert end==2441 and a.checkpoint==c['checkpoint'] and not a.anneal_lr and a.learning_rate==6e-5
assert c['resume_iteration']+c['training_cap_per_arm']//batch==end
fresh.install_native_ppo_hooks()
ins=list(dis.get_instructions(fresh.impl.train))
assert all(k in fresh.impl.train.__code__.co_consts for k in (641,2441,13107200))
assert len([op for op in ins if op.argval=='audit_initialize'])>=1
state=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
assert any(k.startswith('actor_mean') for k in state) and any(k.startswith('critic') for k in state)
print('preflight PASS',end,len(state))
"""
z=subprocess.run([str(py),'-B','-c',pre,str(parent/'latest.pt')],cwd=root,env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
print(z.stdout[-300:],z.stderr[-600:]);assert z.returncode==0
dump(root/'CPU_PREFLIGHT.json',dict(rc=0,start_iteration=offset+1,end_iteration=end,total_steps=end*batch,additional_steps=extra))
manifest={k:digest(root/k) for k in [*manifest,'wait_parent.py']}
dump(root/'SOURCE_MANIFEST.json',manifest)
manifest['SOURCE_MANIFEST.json']=digest(root/'SOURCE_MANIFEST.json')
fields=('priority','priority_tier_requested','task','method','allowed_gpus','preferred_gpu','measured_peak_mib','peak_reference_scope','resource_qualified','max_runtime_seconds','output_ceiling_bytes','guard_retry','automatic_retry','auto_extend')
row={k:old[k] for k in fields}
row.update(id=root.name,status='queued',hold_reason='waiting_for_drawer_round_640_final_weights',
           dependencies=[],workdir=str(root),kind='authorized-ours-PPO',env=env,
           command=[str(py),'-B','-u',str(root/'pipeline.py')],log=str(root/'train.log'),
           supervisor_log=str(root/'canonical_guard.log'),resume_checkpoint=str(root/'parent_final.pt'),
           training_budget=extra,adam_budget=(end-offset)*128,
           evaluation_budget=sum(i%64==1 or i==offset+1 for i in range(offset+1,end+1))*32*480,
           setup_budget=12_000_000,authorization=str(root/'RUN_CONTRACT.json'),transfer_manifest=manifest)
assert dispatcher.verified(row) and dispatcher.new_budget(row)
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    with (Path(dispatcher.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        qp=queue/'queue.jsonl';raw=qp.read_bytes()
        assert not any(json.loads(l)['id']==root.name for l in raw.splitlines() if l.strip())
        rp=queue/'output_reservations.json';rs=json.loads(rp.read_text())
        assert dispatcher.storage_ok() and shutil.disk_usage(root).free>=row['output_ceiling_bytes']+2_000_000_000
        rs['jobs'][root.name]=dict(workdir=str(root),ceiling_bytes=row['output_ceiling_bytes'],status='authorized_drawer_continuation',evidence=str(root/'RUN_CONTRACT.json'))
        atomic(rp,json.dumps(rs,indent=2).encode())
        atomic(qp,raw+(b'' if raw.endswith(b'\n') else b'\n')+json.dumps(row).encode()+b'\n')
with (root/'parent_wait.log').open('ab') as log:
    proc=subprocess.Popen([sys.executable,'-B','-u',str(root/'wait_parent.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
time.sleep(1)
assert proc.poll() is None or (root/'PARENT_BOUND.json').exists()
receipt=dict(job=root.name,parent=parent.name,status=row['status'],hold_reason=row['hold_reason'],
             authorized_total=cap,planned_total=end*batch,additional_steps=extra,
             starts_at_iteration=offset+1,ends_at_iteration=end,cpu_waiter_pid=proc.pid,created=time.time())
dump(root/'REGISTERED.json',receipt)
print(json.dumps(receipt))
