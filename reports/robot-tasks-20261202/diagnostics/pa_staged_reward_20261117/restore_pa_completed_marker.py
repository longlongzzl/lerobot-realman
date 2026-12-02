from pathlib import Path
import fcntl,json,sys
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16'); sys.path.insert(0,str(Q));import unified_dispatcher as d
W=Q.parent/'pa_retry_paired_20261127_r1'
with (Q/'queue.lock').open('a') as q,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as a:
 fcntl.flock(q,fcntl.LOCK_EX);fcntl.flock(a,fcntl.LOCK_EX)
 p=Q/'serial_start.json'; archived=W/'completed_serial_start.json'
 if not p.exists() and archived.exists() and json.loads(archived.read_bytes())['id']==W.name:
  archived.rename(p);print('original marker restored')
 else:print('no change')
