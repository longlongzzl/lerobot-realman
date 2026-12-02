from pathlib import Path
import json,fcntl,time,hashlib,sys
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
p=Path('/data-training/zz/claude_robot_rl/claude_gpu_leases/gpu1_claude_pa_home_v9r_s1/owner.json')
with (q/'queue.lock').open('a') as ql,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as al:
 fcntl.flock(ql,fcntl.LOCK_EX);fcntl.flock(al,fcntl.LOCK_EX)
 old=json.loads(p.read_bytes());assert old['worker_pid']==696972 and old['task']=='pa_home_scratch_v9r_s1'
 cmd=(Path('/proc')/str(old['worker_pid'])/'cmdline').read_bytes().decode().replace('\0',' ')
 assert 'codex app-server daemon pid-update-loop' in cmd
 evidence=dict(previous=old,current_cmdline=cmd,reason='recorded training PID reused by unrelated process',checked=time.time())
 backup=p.parent/'stale_pid_reuse_20261130.json';assert not backup.exists();d.atomic(backup,evidence)
 old.update(status='idle_stale_pid_reused',reconciled_at=time.time(),reconciliation=str(backup));d.atomic(p,old)
 print(d.allocator_check_empty_gpu(1,'GPU-34981d15-d4cf-c01a-6806-cf9ec6fad89d',[],dict(require_empty_gpu=True)))

