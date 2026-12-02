from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'tmp/drawer_grasp_restore_20261114'));from drawer_zz_ssh import run_python
names=sys.argv[2:];job=sys.argv[1]
assert job.startswith('drawer_v44_soft_') and set(names)<=set(['scene.py','finetune.py','evaluate_actor.py','pipeline.py'])
files={f:(root/f).read_text() for f in names}
s="""import json,fcntl,hashlib,os,sys
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
w=q.parent/JOB
def commit(p,data):
 t=p.with_suffix(p.suffix+'.drawer-patch.tmp')
 with t.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 t.replace(p)
with (q/'queue.lock').open('a') as a:
 fcntl.flock(a,fcntl.LOCK_EX)
 with (Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as b:
  fcntl.flock(b,fcntl.LOCK_EX);qp=q/'queue.jsonl';ll=qp.read_bytes().splitlines(keepends=True);i=next(i for i,l in enumerate(ll) if json.loads(l)['id']==w.name)
  row=json.loads(ll[i]);assert row['status']=='queued' and d.verified(row) and not (w/'STARTED.json').exists()
  m=json.loads((w/'SOURCE_MANIFEST.json').read_text())
  for n,v in files.items():
   compile(v,n,'exec');data=v.encode();commit(w/n,data);m[n]=hashlib.sha256(data).hexdigest()
  data=json.dumps(m,indent=2).encode();commit(w/'SOURCE_MANIFEST.json',data);row['transfer_manifest']={**m,'SOURCE_MANIFEST.json':hashlib.sha256(data).hexdigest()};assert d.verified(row)
  ll[i]=json.dumps(row).encode()+bytes([10]);commit(qp,b''.join(ll));print('queued manifest verified')
"""
z=run_python('zz-drawer',('files='+repr(files)+'\nJOB='+repr(job)+'\n'+s).encode());print(z.stdout.decode(),z.stderr.decode());z.check_returncode()

