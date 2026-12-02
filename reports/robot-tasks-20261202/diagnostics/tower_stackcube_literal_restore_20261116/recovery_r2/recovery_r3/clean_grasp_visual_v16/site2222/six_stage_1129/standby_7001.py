from pathlib import Path
import fcntl,json,os,time
q=Path('/myhome/lpy/claude_exp_7001/claude_queue')
job='ours_tower_open_plateau_ppo_s1_7001_20261130_r2'
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    p=q/'queue.jsonl';raw=p.read_bytes();ls=raw.splitlines(keepends=True)
    target=[(i,json.loads(l)) for i,l in enumerate(ls) if json.loads(l).get('id')==job]
    assert len(target)==1
    i,r=target[0]
    assert r['status']=='queued' and r['priority']==90 and not (q/(job+'.launch.json')).exists() and not (Path(r['workdir'])/'GUARD_CLAIM.json').exists()
    r.update(status='held',hold_reason='Same cold PPO seed transferring to validated 2222 for empty GPU admission; prevent a duplicate launch.')
    ls[i]=json.dumps(r,sort_keys=True).encode()+b'\n'
    t=q/(job+'.hold.tmp');t.write_bytes(b''.join(ls));os.replace(t,p)
print(json.dumps(dict(id=job,status='held',started=False)))
