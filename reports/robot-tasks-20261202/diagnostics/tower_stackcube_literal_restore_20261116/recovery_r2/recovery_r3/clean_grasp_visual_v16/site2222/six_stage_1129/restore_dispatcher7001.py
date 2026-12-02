from pathlib import Path
import fcntl,hashlib,json,os,subprocess,sys,time
q=Path('/myhome/lpy/claude_exp_7001/claude_queue')
src=q/'unified_dispatcher.py'
job='ours_tower_open_plateau_ppo_s1_7001_20261130_r2'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='269c15927e68381d25a032c902d35d748abf356b6d8c1fdef3cc978f99a719e1'
sys.path.insert(0,str(q))
import unified_dispatcher as d
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    obs=[r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if r.get('status') in ('queued','starting','running')]
    assert len(obs)==1 and obs[0]['id']==job and obs[0]['status']=='queued'
    r=obs[0]
    assert r['allowed_gpus']==[3] and r['require_empty_gpu'] and r['priority']==90 and not r['parent_checkpoint'] and d.verified(r) and d.storage_ok()
    cmd=['nvidia-smi','--id=3']
    assert not d.command(cmd+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    uid,total,free,used,util=[v.strip() for v in d.command(cmd+['--query-gpu=uuid,memory.total,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits']).split(',')]
    assert int(used)<2048 and int(util)<=10 and not d.active_leases(3,uid) and d.admission(dict(r),3,uid,int(total),int(free),[])[0]
    before=json.loads((q/'dispatcher.pid.json').read_bytes())
    assert not Path('/proc',str(before['pid'])).exists()
    with (q/'dispatcher.lock').open('a') as lock2:
        fcntl.flock(lock2,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (q/'dispatcher.log').open('ab') as log:
        p=subprocess.Popen([sys.executable,'-B','-u',str(src)],cwd=str(q),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1.5)
after=json.loads((q/'dispatcher.pid.json').read_bytes())
assert p.poll() is None and after['pid']==p.pid
print(json.dumps(dict(restored=True,job=job,pid=p.pid,gpu=3,used_mib_before=int(used),prior_compute_processes=0)))
