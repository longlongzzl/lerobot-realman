from pathlib import Path
import fcntl,json,time,sys
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
job_id='pa_retry_paired_20261127_r1'
read=lambda p:json.loads(p.read_text())
with (Q/'queue.lock').open('a') as q,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as a:
 fcntl.flock(q,fcntl.LOCK_EX);fcntl.flock(a,fcntl.LOCK_EX)
 p=Q/'serial_start.json'
 if p.exists() and read(p).get('id')==job_id:
  row=next(x for x in map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()) if x['id']==job_id)
  result=read(Q/(job_id+'.result.json'))
  assert row['status']==result['status']=='completed' and result['exit_code']==0
  assert read(Path(row['lease']))['status']=='idle'
  archived=Path(row['workdir'])/'completed_serial_start.json'
  assert not archived.exists();p.rename(archived);print(json.dumps(dict(completed_job=job_id,archived=True)))
 else:print(json.dumps(dict(already_released=True)))

