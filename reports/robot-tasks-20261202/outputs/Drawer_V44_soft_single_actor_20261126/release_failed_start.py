from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tmp/drawer_grasp_restore_20261114'));from drawer_zz_ssh import run_python
job=sys.argv[1];assert job.startswith('drawer_v44_soft_')
s="""import os,json,fcntl,sys
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
marker=q/'serial_start.json'
with (q/'queue.lock').open('a') as a:
 fcntl.flock(a,fcntl.LOCK_EX)
 with (Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  rows=[json.loads(l) for l in (q/'queue.jsonl').read_text().splitlines() if l]
  if marker.exists() and json.loads(marker.read_text())['id']==JOB:
   old=json.loads(marker.read_text());r=next(x for x in rows if x['id']==JOB)
   result=json.loads((q/(JOB+'.result.json')).read_text());assert r['status']==result['status']=='failed'
   assert not any(Path('/proc/'+str(pid)).exists() for pid in (r['supervisor_pid'],result['worker_pid']))
   assert not any(v.get('task')==JOB for g in range(8) for _,v in d.active_leases(g,''))
   previous=sorted((x for x in rows if x.get('start_time',0)>0 and x['start_time']<old['started'] and x['status'] in ('running','completed')),key=lambda x:x['start_time'])[-1]
   hp=Path(previous['workdir'])/'health.jsonl';hs=[json.loads(l) for l in hp.read_text().splitlines() if l]
   assert hp.stat().st_mtime>=previous['start_time'] and len(hs)>=3 and all(x['healthy'] for x in hs[-3:])
   with (Path(r['workdir'])/'terminal_serial_marker.json').open('x') as f:json.dump(old,f)
   tmp=Path(r['workdir'])/'restore_serial_marker.tmp'
   with tmp.open('x') as f:json.dump(dict(id=previous['id'],workdir=previous['workdir'],started=previous['start_time']),f,indent=2);f.flush();os.fsync(f.fileno())
   tmp.replace(marker)
  print('ready',d.serial_ready(rows), 'marker',json.loads(marker.read_text())['id'])
"""
z=run_python('zz-drawer',('JOB='+repr(job)+'\n'+s).encode());print(z.stdout.decode(),z.stderr.decode());z.check_returncode()

