from pathlib import Path
import os,signal,sys,time,json,fcntl
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(Q));import unified_dispatcher as d
mid='pa_grasp_fresh50m_zz_20261126_r1';sid='pa_retry_grip_sampling_20261128_r1'
with (Q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
 m,s=[next(x for x in rows if x['id']==i) for i in (mid,sid)]
 assert m['status']=='running' and not m['automatic_retry'] and not m['guard_retry'] and s['status']=='queued'
 sup=m['supervisor_pid'];cmd=(Path('/proc')/str(sup)/'cmdline').read_bytes().split(b'\0')
 assert str(Q/(mid+'.launch.json')).encode() in cmd and b'--worker' in cmd and str(Q/'unified_dispatcher.py').encode() in cmd
 w=Path(m['workdir']);ck=w/'artifacts/latest.pt';assert ck.stat().st_size>1000000
 lease=json.loads(Path(m['lease']).read_bytes());assert lease['task']==mid and lease['supervisor_pid']==sup
 r='user requested rollback to the prior grasp checkpoint'
 s.update(status='cancelled',reason=r,finished=time.time());d.save_queue(rows)
 os.kill(sup,signal.SIGTERM)
 print(json.dumps(dict(supervisor=sup,latest=str(ck),native=lease.get('worker_pid'),supplement=s['status'])))
