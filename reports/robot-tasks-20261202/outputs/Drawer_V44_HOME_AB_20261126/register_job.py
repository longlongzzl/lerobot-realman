"""Submit one matched job through the shared zz dispatcher under its allocation locks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tmp/drawer_grasp_restore_20261114'))
from drawer_zz_ssh import run_python

identity=sys.argv[1]
assert identity.startswith('drawer_v44_home_pair_20261126_r') and identity.rsplit('r',1)[1].isdigit()
script="""from pathlib import Path
import json,os,sys,time,fcntl,hashlib,shutil
host=Path('/data-training/zz/claude_robot_rl');q=host/'out/dispatcher_ops16';root=q.parent/ID
sys.path.insert(0,str(q));import unified_dispatcher as d
read=lambda name:json.loads((root/name).read_text())
contract=read('RUN_CONTRACT.json')
assert contract['training_cap_per_arm']==3145728 and read('CPU_PREFLIGHT.json')['rc']==0
manifest=read('SOURCE_MANIFEST.json');manifest['SOURCE_MANIFEST.json']=hashlib.sha256((root/'SOURCE_MANIFEST.json').read_bytes()).hexdigest()
row=dict(id=ID,status='queued',priority=10,priority_tier_requested=2,dependencies=[],task='drawer_v44_frozen_front_home_pair',
  method='postrelease_action_ppo_absolute_vs_measured_delta',kind='authorized-ours-PPO',allowed_gpus=[2,4],preferred_gpu=4,
  workdir=str(root),command=[str(host/'envs/maniskill3/bin/python'),'-B','-u',str(root/'pipeline.py')],env=read('RUNTIME_ENV.json'),
  log=str(root/'train.log'),supervisor_log=str(root/'canonical_guard.log'),measured_peak_mib=13896,
  peak_reference_scope='Prior native 128-lane zz Drawer training reference, not a new peak measurement.',
  resource_qualified=False,automatic_retry=False,guard_retry=False,auto_extend=False,max_runtime_seconds=14*3600,
  output_ceiling_bytes=512*1024**2,adam_budget=2*768*48,training_budget=2*3145728,evaluation_budget=350000,setup_budget=1600000,
  resume_checkpoint=str(root/'absolute.pt'),authorization=str(root/'RUN_CONTRACT.json'),transfer_manifest=manifest)
assert d.verified(row) and d.new_budget(row) and d.storage_ok()
def atomic(path,data):
 tmp=path.with_name('.'+ID+'.'+path.name+'.tmp')
 with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 tmp.replace(path)
with (q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with (Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as allocation:
  fcntl.flock(allocation,fcntl.LOCK_EX)
  qp=q/'queue.jsonl';rp=q/'output_reservations.json';before=qp.read_bytes();rows=[json.loads(x) for x in before.splitlines() if x.strip()]
  if any(x['id']==ID for x in rows):print('already registered');sys.exit(0)
  rs=json.loads(rp.read_text());records=rs['jobs'];assert ID not in records
  records[ID]=dict(workdir=str(root),ceiling_bytes=row['output_ceiling_bytes'],status='authorized_drawer_home_comparison',evidence=str(root/'RUN_CONTRACT.json'))
  active={v.get('task') for gpu in range(8) for _,v in d.active_leases(gpu,'')};assert None not in active
  usage=lambda p:int(d.command(['du','-sB1',str(p)]).split()[0])
  sizes={k:usage(Path(records[k]['workdir'])) for k in active|{ID} if k in records}
  ok,why=d.output_decision(usage(Path(d.C['output_root'])),shutil.disk_usage(root).free,records,active,ID,sizes)
  assert ok,why
  admissions=[]
  for gpu in row['allowed_gpus']:
   uid,total,free=map(str.strip,d.command(['nvidia-smi','--id='+str(gpu),'--query-gpu=uuid,memory.total,memory.free','--format=csv,noheader,nounits']).split(','))
   ok,why=d.admission(dict(row),gpu,uid,int(total),int(free),d.active_leases(gpu,uid));admissions.append([gpu,ok,why])
  eligible=[g for g,ok,_ in admissions if ok]
  if eligible and row['preferred_gpu'] not in eligible:row['preferred_gpu']=eligible[0]
  atomic(rp,json.dumps(rs,indent=2).encode());atomic(qp,before+(b'' if before.endswith(bytes([10])) else bytes([10]))+json.dumps(row).encode()+bytes([10]))
  receipt=dict(job=ID,preferred_gpu=row['preferred_gpu'],admissions=admissions,serial_ready=d.serial_ready(rows),at=time.time())
  (root/'REGISTERED.json').write_text(json.dumps(receipt,indent=2))
  print(json.dumps(receipt)[:2400])
"""

result=run_python('zz-drawer',('ID='+repr(identity)+'\n'+script).encode(),timeout=120)
print(result.stdout.decode(),result.stderr.decode(),flush=True)
result.check_returncode()