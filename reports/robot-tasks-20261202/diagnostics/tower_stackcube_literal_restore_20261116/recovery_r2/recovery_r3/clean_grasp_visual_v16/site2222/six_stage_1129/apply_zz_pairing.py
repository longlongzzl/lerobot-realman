"""Load a two-slot queue configuration and update the waiting Tower row under the queue lock."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

entry_bytes = base64.b64decode('ENTRY_PAYLOAD')
compile(entry_bytes, 'site_entry.py', 'exec')
q = Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
job = 'ours_tower_red_center_distance_s1_zz_20261202_r1'
w = q.parent/job
src = q/'unified_dispatcher.py'
sys.path.insert(0, str(q))
import unified_dispatcher as d

def encode(obj):
    return (json.dumps(obj, indent=2)+'\n').encode()
def digest(data):
    return hashlib.sha256(data).hexdigest()
def read(path):
    return json.loads(path.read_bytes())
def replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        tmp=Path(stream.name)
    tmp.chmod(path.stat().st_mode & 0o777)
    os.replace(tmp,path)
def daemon_state():
    pid=read(q/'dispatcher.pid.json')['pid']
    proc=Path('/proc')/str(pid)
    args=proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    assert args[-1] == os.fsencode(src) and b'--worker' not in args and b'--once' not in args
    env=dict(pair.split(b'=',1) for pair in proc.joinpath('environ').read_bytes().split(b'\0') if b'=' in pair)
    return pid,args,env,os.readlink(proc/'cwd')
def restart(args,env,cwd,log):
    with log.open('ab') as stream:
        child=subprocess.Popen(args,env=env,cwd=cwd,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)
    for _ in range(100):
        if read(q/'dispatcher.pid.json')['pid']==child.pid and child.poll() is None:
            return child.pid
        if child.poll() is not None:break
        time.sleep(.1)
    raise RuntimeError('dispatcher startup did not publish its PID')

with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    path=q/'queue.jsonl'
    lines=path.read_bytes().splitlines(keepends=True)
    idx,=[i for i,line in enumerate(lines) if json.loads(line)['id']==job]
    row=json.loads(lines[idx])
    disk=read(w/'row.json')
    spec=read(w/'LONG_SPEC.json')
    pins=read(w/'SOURCE_SHA256.json')
    config=read(q/'config.json')
    assert config['host']=='zz' and config['max_jobs_per_gpu'] in (2,3)
    assert row['status']=='queued' and row['require_empty_gpu'] and d.verified(row)
    assert not (w/'GUARD_CLAIM.json').exists() and not (q/(job+'.launch.json')).exists()
    assert spec['dispatcher_sha256']==digest(src.read_bytes())
    assert disk['transfer_manifest']==row['transfer_manifest']
    oldpid,args,env,cwd=daemon_state()
    d.C['max_jobs_per_gpu']=2
    test=dict(row,require_empty_gpu=False)
    assert not d.allocator_requires_empty_gpu(test)
    raw=d.command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits'])
    options=[]
    for line in raw.splitlines():
        g,u,total,free=map(str.strip,line.split(','))
        g,total,free=map(int,(g,total,free))
        others=d.active_leases(g,u)
        trial=dict(test)
        ok,why=d.admission(trial,g,u,total,free,others)
        if len(others)>=2:assert not ok, (g,why)
        if ok and free >= trial['peak_mib']+8192:
            options.append((len(others),-free,g))
    preferred=min(options)[2] if options else row['preferred_gpu']
    for ob in (spec,disk,row):
        ob['preferred_gpu']=preferred
        ob['resource_reference']['only_empty_card']=False
    for ob in (disk,row):
        ob['require_empty_gpu']=False
    config['max_jobs_per_gpu']=2
    changes={w/'site_entry.py':entry_bytes}
    spec['payload_pins']['site_entry.py']=digest(entry_bytes)
    changes[w/'LONG_SPEC.json']=encode(spec)
    for p,b in changes.items():pins[p.name]=digest(b)
    changes[w/'SOURCE_SHA256.json']=encode(pins)
    for ob in (disk,row):
        for p,b in changes.items():ob['transfer_manifest'][p.name]=digest(b)
    changes[w/'row.json']=encode(disk)
    lines[idx]=json.dumps(row).encode()+b'\n'
    changes[q/'config.json']=encode(config)
    changes[path]=b''.join(lines)
    before={p:p.read_bytes() for p in changes}
    archive=q/('zz_pairing_'+str(time.time_ns()))
    archive.mkdir()
    for p,b in before.items():(archive/p.name).write_bytes(b)
    newpid=None
    stopped=False
    try:
        for p,b in changes.items():replace(p,b)
        assert d.verified(row) and all(digest((w/k).read_bytes())==v for k,v in pins.items())
        assert daemon_state()[0]==oldpid
        os.kill(oldpid,signal.SIGTERM)
        with (q/'dispatcher.lock').open('a') as singleton:
            fcntl.flock(singleton,fcntl.LOCK_EX)
        stopped=True
        newpid=restart(args,env,cwd,archive/'dispatcher.log')
    except BaseException:
        for p,b in before.items():replace(p,b)
        if stopped and newpid is None:restart(args,env,cwd,archive/'restore.log')
        raise
print(json.dumps(dict(job=job,preferred=preferred,project_slots=2,eligible=options,
                      old_daemon=oldpid,new_daemon=newpid,archive=str(archive),manifest_ok=d.verified(row))))
