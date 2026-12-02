"""One CPU dispatcher per host; JSONL + flock; fail-closed admission."""
import os,sys,json,pathlib,fcntl,time,subprocess,shutil,re,hashlib,signal,math
R=pathlib.Path(__file__).resolve().parent
C=json.loads((R/'config.json').read_text())
def atomic(p,d):
 t=p.with_name(p.name+'.%d.tmp'%os.getpid());t.write_text(json.dumps(d,indent=2));t.replace(p)
def emit(event,**data):
 with (R/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),event=event,**data))+'\n')
def command(a):return subprocess.check_output(a,universal_newlines=True)
def mem():
 m={l.split(':')[0]:int(l.split()[1]) for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if len(l.split())>1 and l.split()[1].isdigit()}
 return m['MemAvailable']/m['MemTotal']
def live(pid):
 if not isinstance(pid,int) or pid<=0:return False
 try:return pathlib.Path('/proc',str(pid),'stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
def active_leases(gpu,uuid):
 result=[]
 for root in C['lease_roots']:
  for p in pathlib.Path(root).rglob('*.json'):
   if p.name!='owner.json' and p.parent!=pathlib.Path(root):continue
   if any(x.startswith(('released_','idle_')) for x in p.parts):continue
   try:d=json.loads(p.read_text())
   except Exception:continue
   if not isinstance(d,dict):continue
   if str(d.get('status','')).lower().startswith(('idle','released','finished','complete','paused','failed','stopped')):continue
   match=d.get('gpu_uuid')==uuid or str(d.get('gpu_index',d.get('gpu','')))==str(gpu) or bool(re.match(r'gpu'+str(gpu)+r'[_\.]',p.parent.name if p.name=='owner.json' else p.name))
   if not match:continue
   # An active record without trustworthy PID evidence remains reserved.
   pids=[v for k,v in d.items() if 'pid' in k and isinstance(v,int)]
   if pids and not any(live(v) for v in pids):continue
   result.append((p,d))
 return result
def tier1(p,d):
 text=(str(p)+' '+str(d.get('task',''))).lower()
 if str(d.get('task','')).startswith(('teacher_','baseline_','ppo_','squint_','ours_','bc_','dagger_')) and d.get('priority_tier')==3:return False
 return d.get('priority_tier')==1 or any(t in text for t in ['drawer','domino','peninholder','tower','抓笔','抽屉','多米诺','tier1','priority1']) or bool(re.search(r'(^|[/_\s])pen(?:\d|[_\s]|$)',text))
def budget(d):
 vals=[d.get(k) for k in (['peak_budget_mib'] if isinstance(d.get('peak_budget_mib'),(int,float)) else ['guard_mib','expected_peak_mib','expected_mib','budget_mib'])]
 vals=[float(v) for v in vals if isinstance(v,(int,float))]
 return max(vals) if vals else float('inf')
def dependency_ok(dep):
 p=pathlib.Path(dep['qualification_path'])
 if not p.is_file():return False
 try:
  d=json.loads(p.read_text());ck=pathlib.Path(d['checkpoint'])
  return d['task_version']==dep['task_version'] and d['episodes']>=256 and len(d['scene_seeds'])>=8 and d['deterministic'] is True and d['success_metric']=='success_at_end' and d['success_at_end']>=dep['minimum_success'] and hashlib.sha256(ck.read_bytes()).hexdigest()==d['sha256']
 except Exception:return False
def verified(j):
 for n,h in j.get('transfer_manifest',{}).items():
  p=pathlib.Path(j['workdir'])/n
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:return False
 return bool(j.get('transfer_manifest'))
def storage_ok():
 if C['host']!='7001':return True
 if shutil.disk_usage('/').free<5*1024**3:return False
 used=int(command(['du','-sb',C['data_root']]).split()[0])
 return used<=25*1024**3
def save_queue(rows):
 p=R/'queue.tmp';p.write_text(''.join(json.dumps(j)+'\n' for j in rows));p.replace(R/'queue.jsonl')
def start(j,gpu,uuid,total,others):
 j['owner']='ops13'
 shared=[dict(lease=str(p),task=d.get('task'),budget_mib=budget(d)) for p,d in others]
 guard=int(j['peak_mib']) if others else total-2048
 j['sps_protection']=[dict(lease=str(p),log=d.get('log'),baseline=sps(d.get('log')),baseline_round=round_count(d.get('log'))) for p,d in others if tier1(p,d)]
 lease=pathlib.Path(C['lease_root'])/('gpu%d_queue_%s'%(gpu,j['id']));lease.mkdir(parents=True,exist_ok=True)
 for key in ['exit_code','reason','finished','observed_peak_mib','qualification_checked','qualification_exit_code','adopt_worker_pid']:j.pop(key,None)
 j.update(status='starting',gpu=gpu,gpu_uuid=uuid,guard_mib=guard,lease=str(lease/'owner.json'),shared_with=shared,start_time=time.time())
 atomic(lease/'owner.json',dict(status='starting',task=j['id'],priority_tier=j.get('priority_tier_requested',3),peak_budget_mib=j['peak_mib'],gpu_index=gpu,gpu_uuid=uuid,expected_peak_mib=j['peak_mib'],guard_mib=guard,shared_with=shared,dispatcher_pid=os.getpid(),owner='ops13',started=time.time()))
 launch=R/(j['id']+'.launch.json');atomic(launch,j)
 with pathlib.Path(j['supervisor_log']).open('a') as f:
  p=subprocess.Popen(['nohup',sys.executable,'-B','-u',str(R/'unified_dispatcher.py'),'--worker',str(launch)],cwd=j['workdir'],env=os.environ.copy(),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 j.update(supervisor_pid=p.pid,status='running');emit('dispatched',id=j['id'],gpu=gpu,pid=p.pid,log=j['log'])
def tick():
 with (R/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  rows=[json.loads(l) for l in (R/'queue.jsonl').read_text().splitlines() if l.strip()]
  for j in rows:
   if j['status']=='running':
    result=R/(j['id']+'.result.json')
    if result.exists():
     receipt=json.loads(result.read_text())
     # Legacy receipts called the observed peak "peak_mib". Keep the requested
     # admission budget immutable when incorporating completion metadata.
     if 'peak_mib' in receipt:receipt['observed_peak_mib']=receipt.pop('peak_mib')
     j.update(receipt)
     if receipt.get('reason')=='safe_yield':
      if j.get('owner')=='ops13':j['avoid_shared_leases']=[p['lease'] for p in j.get('sps_protection',[])]
      result.unlink()
    elif not live(j.get('supervisor_pid')):emit('orphan_requires_owner',id=j['id'])
   if j['status']=='completed' and j['id'].startswith('teacher_') and not j.get('qualification_checked'):
    with pathlib.Path(j['supervisor_log']).open('a') as log:
     result=subprocess.run([j['command'][0],'-B',str(R/'queue_qualify_teacher.py'),str(R/(j['id']+'.launch.json'))],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
    j['qualification_checked']=True;j['qualification_exit_code']=result.returncode
  # Existing workers, guards, and leases are immutable in ops13.
  if mem()<.4 or not storage_ok():
   emit('admission_paused',ram=mem(),storage_ok=storage_ok());save_queue(rows);return
  # Query physical free memory first, then inspect leases under allocation lock.
  gpurows=command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).splitlines()
  alloc=pathlib.Path(C['lease_root'])/'.unified_queue_allocation.lock'
  with alloc.open('a') as allocation:
   fcntl.flock(allocation,fcntl.LOCK_EX)
   cards=[]
   for line in gpurows:
    g,u,t,f=[x.strip() for x in line.split(',')];cards.append((int(g),u,int(t),int(f)))
   for j in sorted(rows,key=job_order):
    if j['status']!='queued' or j.get('hold_reason'):continue
    if not all(dependency_ok(d) for d in j['dependencies']):continue
    reasons=[]
    for g,u,t,f in sorted(cards,key=lambda c:(c[0]!=j.get('preferred_gpu'),c[0])):
     others=active_leases(g,u)
     ok,evidence=admission(j,g,u,t,f,others)
     if not ok:
      reasons.append([g,'actual memory admission',evidence]);continue
     j['admission_evidence']=evidence
     if not verified(j):j.update(status='blocked',reason='transfer manifest mismatch');break
     available=time.time();start(j,g,u,t,others)
     emit('dispatch_latency',id=j['id'],eligible_at=available,latency_seconds=time.time()-available,order=job_order(j))
     # Refresh physical memory before considering another job; leases already reserve its full budget.
     cards=[]
     for line in command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).splitlines():
      gg,uu,tt,ff=[x.strip() for x in line.split(',')];cards.append((int(gg),uu,int(tt),int(ff)))
     break
    if j['status']=='queued':emit('not_dispatched',id=j['id'],reasons=reasons,order=job_order(j))
  save_queue(rows)
def proc_tree(root):
 parents={}
 for p in pathlib.Path('/proc').glob('[0-9]*'):
  try:
   tail=(p/'stat').read_text().rsplit(')',1)[1].split();parents[int(p.name)]=int(tail[1])
  except (OSError,ValueError,IndexError):pass
 result={root}
 while True:
  new={p for p,pp in parents.items() if pp in result}-result
  if not new:return result
  result.update(new)

def birth(pid):
 try:return pathlib.Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
 except (OSError,IndexError):return None

def terminate_tree(pids):
 # Only callers' recorded descendants; never a GPU-wide or name-based kill.
 for sig,wait in [(signal.SIGTERM,5),(signal.SIGKILL,1)]:
  for pid in pids:
   if isinstance(pids,dict) and birth(pid)!=pids[pid]:continue
   if live(pid):
    try:os.kill(pid,sig)
    except ProcessLookupError:pass
  until=time.time()+wait
  while any(live(pid) for pid in pids) and time.time()<until:time.sleep(.2)

def job_order(j):
 # Numeric priority identifies the existing scheduling band; resumes lead inside that band.
 band=int(j['priority'])//10
 resume=bool(j.get('resume_checkpoint') and pathlib.Path(j['resume_checkpoint']).is_file())
 return (j.get('priority_tier_requested',3),band,not resume,int(j['priority']),j['id'])

def recover_orphan(j):
 lease=pathlib.Path(j.get('lease','/nonexistent'))
 if not lease.exists():j.update(status='failed',reason='supervisor disappeared');return
 d=json.loads(lease.read_text());pids={int(pid):v for pid,v in d.get('tracked_births',{}).items()}
 root=d.get('worker_pid');expected=d.get('worker_birth',d.get('tracked_births',{}).get(str(root)))
 if live(root) and expected is not None and birth(root)==expected:pids.update({pid:birth(pid) for pid in proc_tree(root)})
 terminate_tree(pids)
 d.update(status='idle',reason='orphan supervisor; owned descendants cleaned',finished=time.time());atomic(lease,d)
 j.update(status='failed',reason=d['reason'])
 emit('orphan_cleaned',id=j['id'],pids=sorted(pids))

def prepare_resume(j):
 checkpoint=pathlib.Path(j['resume_checkpoint'])
 if j.get('tower_resume'):return
 if j['id'].startswith('teacher_'):j.setdefault('env',{})['QUEUE_RESUME']=str(checkpoint)
 elif j['id'].startswith('squint_') or any(pathlib.Path(str(x)).name=='b6_squint_entry.py' for x in j['command']):j.setdefault('env',{})['SQUINT_RESUME']=str(checkpoint)
 else:
  side=json.loads(checkpoint.with_suffix(checkpoint.suffix+'.json').read_text())
  meta=R/(j['id']+'.resume.json')
  atomic(meta,dict(checkpoint=str(checkpoint),cursor_iteration=side['iteration'],cursor_step=side.get('global_step',side.get('step')),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),best_score=j.get('best_score',0)))
  j.setdefault('env',{})['B1_RESUME_META']=str(meta)

def reconcile(rows):
 for j in rows:
  if j['status']!='running' or not j.get('lease'):continue
  p=pathlib.Path(j['lease'])
  if not p.exists():continue
  d=json.loads(p.read_text())
  if not live(d.get('supervisor_pid')):continue
  others=[(lp,ld) for lp,ld in active_leases(j['gpu'],j['gpu_uuid']) if lp!=p]
  if any(tier1(lp,ld) or ld.get('priority_tier')==2 for lp,ld in others):
   request=R/(j['id']+'.yield.json')
   if not request.exists():
    atomic(request,dict(requested=time.time(),reason='higher priority needs card',checkpoint=j.get('resume_checkpoint')))
    emit('safe_yield_requested',id=j['id'])

def worker(path):
 j=json.loads(pathlib.Path(path).read_text());lease=pathlib.Path(j['lease']);p=None;reason=None;peak=0;tracked={};rc=None;delegated=False
 d=json.loads(lease.read_text());d.update(supervisor_pid=os.getpid(),priority_tier=j.get('priority_tier_requested',3),peak_budget_mib=j['peak_mib'],expected_peak_mib=j['peak_mib'],guard_mib=j['guard_mib'])
 adopted=j.get('adopt_worker_pid');stopping=[False];detaching=[False]
 def stop(sig,frame):stopping[0]=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 signal.signal(signal.SIGUSR1,lambda sig,frame:detaching.__setitem__(0,True))
 try:
  if adopted:
   assert live(adopted),'adopted worker missing'
   root=adopted;peak=int(d.get('peak_mib',0))
  else:
   with (pathlib.Path(C['lease_root'])/'.unified_queue_allocation.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    free=int(command(['nvidia-smi','--id='+j['gpu_uuid'],'--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
    others=[(lp,ld) for lp,ld in active_leases(j['gpu'],j['gpu_uuid']) if lp!=lease]
    total=int(command(['nvidia-smi','--id='+j['gpu_uuid'],'--query-gpu=memory.total','--format=csv,noheader,nounits']).strip())
    ok,evidence=admission(j,j['gpu'],j['gpu_uuid'],total,free,others)
    assert ok,('memory admission changed',evidence)
   assert mem()>=.4 and storage_ok() and verified(j),'RAM/storage/manifest changed'
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=j['gpu_uuid'],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',NO_ALBUMENTATIONS_UPDATE='1')
   for key,sub in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch'),('CUDA_CACHE_PATH','cache/cuda'),('MPLCONFIGDIR','cache/mpl'),('HF_HOME','cache/hf')]:
    q=pathlib.Path(j['workdir'])/sub;q.mkdir(parents=True,exist_ok=True);env[key]=str(q)
   env.update(j.get('env',{}))
   with pathlib.Path(j['log']).open('a') as f:
    p=subprocess.Popen(j['command'],cwd=j['workdir'],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   root=p.pid
  root_birth=birth(root)
  d.update(status='running',worker_pid=root,worker_birth=root_birth,log=j['log']);atomic(lease,d)
  checkpoint=pathlib.Path(j.get('resume_checkpoint','/nonexistent'));yield_seen=None;baseline=None
  while live(root) and birth(root)==root_birth:
   if detaching[0]:delegated=True;return
   tracked.update({pid:birth(pid) for pid in proc_tree(root)});used=0
   for row in command(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits']).splitlines():
    a,b=row.split(',')
    pid=int(a.strip())
    if pid in tracked and birth(pid)==tracked[pid]:used+=int(b.strip())
   peak=max(peak,used);d.update(peak_mib=peak,tracked_pids=sorted(tracked),tracked_births=tracked,updated=time.time());atomic(lease,d)
   if j.get('owner')=='ops13':
    for protected in j.get('sps_protection',[]):
     current=sps(protected.get('log')); rounds=round_count(protected.get('log'))
     if protected.get('baseline') and rounds>=protected.get('baseline_round',0)+3 and current and current<.65*protected['baseline']:
      request=R/(j['id']+'.yield.json')
      if not request.exists():atomic(request,dict(reason='tier1 SPS drop >35%',baseline=protected['baseline'],current=current))
   request=R/(j['id']+'.yield.json')
   if request.exists():
    if yield_seen is None:
     yield_seen=time.time();baseline=checkpoint.stat().st_mtime_ns if checkpoint.exists() else None
    # Only yield after the next complete checkpoint with a matching SHA sidecar.
    side=checkpoint.with_suffix(checkpoint.suffix+'.json')
    if checkpoint.exists() and checkpoint.stat().st_mtime_ns!=baseline:
     if side.exists():
      meta=json.loads(side.read_text())
      if meta.get('sha256')==hashlib.sha256(checkpoint.read_bytes()).hexdigest():reason='safe_yield';break
     elif j.get('tower_resume') and time.time()-checkpoint.stat().st_mtime>5:
      reason='safe_yield';break
     elif j['id'].startswith('teacher_') and time.time()-checkpoint.stat().st_mtime>5:
      digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
      validator="import torch,sys;d=torch.load(sys.argv[1],map_location='cpu',weights_only=False);assert all(k in d for k in ['agent','actor_optimizer','critic_optimizer','rng_python','rng_numpy','rng_torch','rng_cuda','iteration','step'])"
      check=subprocess.run([j['command'][0],'-B','-c',validator,str(checkpoint)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(pathlib.Path(j['workdir'])/'tmp')),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
      if check.returncode==0 and digest==hashlib.sha256(checkpoint.read_bytes()).hexdigest():reason='safe_yield';break
   if time.time()-j['start_time']>j.get('max_runtime_seconds',10**10):reason='runtime budget';break
   if stopping[0] or used>j['guard_mib'] or mem()<.15:
    reason='owner_stop' if stopping[0] else 'vram' if used>j['guard_mib'] else 'ram';break
   time.sleep(5)
  if reason:terminate_tree(tracked)
  if p:rc=p.wait(timeout=45)
  else:
   # Adoption cannot waitpid the old worker. Verify the trainer's final reports instead.
   reports=pathlib.Path(j['workdir'])/'reports'
   validation=checkpoint.parent/'validation.json'
   complete=(reports/'final_heldout.json').is_file() and (reports/'best_heldout.json').is_file()
   if j['id'].startswith('teacher_'):complete=validation.is_file() and validation.stat().st_mtime>=j.get('start_time',0)
   rc=0 if complete else None
  if any(live(pid) for pid in tracked):terminate_tree(tracked)
  if reason=='vram' and not j.get('guard_retry') and checkpoint.is_file():
   others=[(lp,ld) for lp,ld in active_leases(j['gpu'],j['gpu_uuid']) if lp!=lease]
   total=int(command(['nvidia-smi','--id='+j['gpu_uuid'],'--query-gpu=memory.total','--format=csv,noheader,nounits']).strip())
   free=int(command(['nvidia-smi','--id='+j['gpu_uuid'],'--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
   revised=peak+2048
   if not others and revised<=total-2048 and free>=revised:
    prepare_resume(j);j.update(guard_retry=True,peak_mib=revised,guard_mib=revised);j.pop('adopt_worker_pid',None)
    atomic(pathlib.Path(path),j);emit('guard_resume_once',id=j['id'],budget_mib=revised)
    delegated=True;worker(path);return
 except BaseException as e:
  reason=repr(e)
  if p:tracked.update({pid:birth(pid) for pid in proc_tree(p.pid)})
  terminate_tree(tracked)
 finally:
  if delegated:return
  if reason=='safe_yield':
   prepare_resume(j)
   if j.get('owner')=='ops13':
    for protected in j.get('sps_protection',[]):
     current=sps(protected.get('log')); rounds=round_count(protected.get('log'))
     if protected.get('baseline') and rounds>=protected.get('baseline_round',0)+3 and current and current<.65*protected['baseline']:
      request=R/(j['id']+'.yield.json')
      if not request.exists():atomic(request,dict(reason='tier1 SPS drop >35%',baseline=protected['baseline'],current=current))
   request=R/(j['id']+'.yield.json')
   if request.exists():request.unlink()
   atomic(pathlib.Path(path),j)
  result=dict(status='queued' if reason=='safe_yield' else 'completed' if rc==0 and reason is None else 'failed',worker_pid=d.get('worker_pid'),exit_code=rc,reason=reason,observed_peak_mib=peak,finished=time.time())
  if reason=='safe_yield':result['env']=j.get('env',{})
  atomic(R/(j['id']+'.result.json'),result);d.update(result,status='idle');atomic(lease,d);emit('worker_finished',id=j['id'],**result)

def log_text(path):
 try:
  with open(path,'rb') as f:
   f.seek(0,2);n=f.tell();f.seek(max(0,n-2000000));return f.read().decode('utf8','replace')
 except (OSError,TypeError):return ''
def sps(path):
 vals=re.findall(r'(?:SPS[:= ]+|"sps"\s*:\s*)([0-9.]+)',log_text(path),re.I)
 return sum(float(v) for v in vals[-3:])/len(vals[-3:]) if vals else None
def round_count(path):return len(re.findall(r'(?:SPS[:= ]+|"sps"\s*:\s*)[0-9.]+',log_text(path),re.I))
def measured(d):
 vals=[]
 paths=[d.get('log')]
 if d.get('workdir'):
  w=pathlib.Path(d['workdir']);paths.extend(str(w/x) for x in ['health.jsonl','iteration_memory.jsonl','pi1prime/iteration_memory.jsonl'])
 if d.get('log'):
  lp=pathlib.Path(d['log']);paths.extend([str(lp.with_name(lp.stem+'_resources.jsonl')),str(lp.parent/'health.jsonl')])
 for p in paths:
  for v in re.findall(r'["\'](?:process_mib|used_mib|used_memory_mib)["\']\s*:\s*([0-9.]+)',log_text(p)):
   vals.append(float(v))
 # peak_mib is an observed runtime sample, never a lease budget.
 if isinstance(d.get('peak_mib'),(int,float)):vals.append(d['peak_mib'])
 return max(vals) if vals else None
def new_budget(j):
 peak=j.get('measured_peak_mib') or measured(j)
 if not peak:return False
 j['measured_peak_mib']=peak
 j['peak_mib']=int(math.ceil(peak*(1 if j.get('validated_rebuilds',0)>=8 and j.get('evaluation_peak_covered') else 1.2)))+1024
 j['budget_basis']='30b measured peak; validated rebuilds=%s'%j.get('validated_rebuilds',0)
 return True
def admission(j,g,u,total,free,others):
 if any(str(p) in j.get('avoid_shared_leases',[]) for p,d in others):return False,dict(reason='prior tier1 SPS regression; wait for another sharing slot')
 if not new_budget(j):return False,dict(reason='no measured/smoke peak evidence')
 apps=[]
 for row in command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits']).splitlines():
  uu,pid,used=[x.strip() for x in row.split(',')]
  if uu==u:apps.append((int(pid),int(used)))
 accounted=set();peaks=[]
 for p,d in others:
  ids=set()
  for key in ['worker_pid','supervisor_pid']:
   if live(d.get(key)):ids.update(proc_tree(d[key]))
  actual=sum(v for pid,v in apps if pid in ids and pid not in accounted);accounted.update(ids)
  peak=measured(d)
  # A starting worker has not allocated CUDA yet: reserve its NEW budget until observable.
  if d.get('status')=='starting' or (d.get('owner')=='ops13' and time.time()-d.get('started',0)<120):peak=max(peak or 0,budget(d))
  peaks.append(dict(lease=str(p),peak_mib=max(peak or actual,actual)))
 untracked=sum(v for pid,v in apps if pid not in accounted)
 peak_sum=sum(x['peak_mib'] for x in peaks)+untracked
 estimate=j['measured_peak_mib']; b=j['peak_mib']
 detail=dict(total=total,free=free,current_used=total-free,new_budget=b,peak_sum=peak_sum,existing=peaks,untracked=untracked)
 return free>=estimate+2048 and total-free+b+1536<=total and peak_sum+b+1536<=total,detail

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2])
 else:
  instance=(R/'dispatcher.lock').open('a');fcntl.flock(instance,fcntl.LOCK_EX|fcntl.LOCK_NB)
  atomic(R/'dispatcher.pid.json',dict(pid=os.getpid(),started=time.time(),host=C['host']))
  if '--once' in sys.argv:tick()
  else:
   emit('dispatcher_started',pid=os.getpid(),nice=os.nice(0))
   while True:
    try:tick()
    except Exception as e:emit('tick_error',error=repr(e))
    time.sleep(30)
