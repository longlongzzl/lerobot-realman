"""Repair our queued copy and retire only our terminal, unleased failed-start marker."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tmp/drawer_grasp_restore_20261114'));from drawer_zz_ssh import run_python
source=(Path(__file__).resolve().parent/'scene.py').read_text(encoding='utf8')
code="""from pathlib import Path
import os,sys,hashlib,json,fcntl,subprocess,time
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
old='drawer_v44_soft_probe_20261126_r1';target='drawer_v44_soft_train_20261126_r1';w=q.parent/target
digest=lambda b:hashlib.sha256(b).hexdigest()
def put(p,data):
 t=p.with_name(p.name+'.drawer-repair.tmp')
 with t.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 os.replace(t,p)
with (q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with (Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as allocation:
  fcntl.flock(allocation,fcntl.LOCK_EX)
  qp=q/'queue.jsonl';lines=qp.read_bytes().splitlines(keepends=True);rows=[json.loads(l) for l in lines]
  oi=next(i for i,r in enumerate(rows) if r['id']==old);j=rows[oi]
  result=json.loads((q/(old+'.result.json')).read_text())
  assert j['status']=='failed' and result['status']=='failed' and result['exit_code']!=0
  assert not any(a.get('task')==old for g in range(8) for _,a in d.active_leases(g,''))
  assert all(not Path('/proc/'+str(pid)).exists() for pid in [j['supervisor_pid'],result['worker_pid']])
  i=next(i for i,r in enumerate(rows) if r['id']==target);row=rows[i]
  assert row['status']=='queued' and not (w/'STARTED.json').exists() and d.verified(row)
  manifest=json.loads((w/'SOURCE_MANIFEST.json').read_text())
  compile(SOURCE,'scene.py','exec');assert 'material=friction_material()' in SOURCE
  put(w/'scene.py',SOURCE.encode());manifest['scene.py']=digest(SOURCE.encode())
  data=json.dumps(manifest,indent=2).encode();put(w/'SOURCE_MANIFEST.json',data)
  row['transfer_manifest']={**manifest,'SOURCE_MANIFEST.json':digest(data)}
  assert d.verified(row)
  lines[i]=json.dumps(row).encode()+bytes([10]);put(qp,b''.join(lines))
  marker=q/'serial_start.json'
  if marker.exists() and json.loads(marker.read_text())['id']==old:
   dest=q.parent/old/'retired_terminal_serial_start.json'
   assert not dest.exists()
   os.rename(marker,dest)
  print('pending manifest verified; terminal failed probe archived',d.serial_ready(rows))
"""
r=run_python('zz-drawer',('SOURCE='+repr(source)+'\n'+code).encode(),timeout=90);print(r.stdout.decode(),r.stderr.decode());r.check_returncode()

