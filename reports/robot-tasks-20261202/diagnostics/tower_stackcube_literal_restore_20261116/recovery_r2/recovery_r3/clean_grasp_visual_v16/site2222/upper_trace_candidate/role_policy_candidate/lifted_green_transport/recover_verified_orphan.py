"""Identify only processes holding or waiting on this diagnostic checkpoint lock."""
from pathlib import Path
import ast,base64,fcntl,hashlib,json,os

folder=Path('/data4/py/diag_tower_green_postlift_checkpoints_2222_20261126')
path=folder/'.snapshot.lock'
st=path.stat()
owners=[]
for line in Path('/proc/locks').read_text().splitlines():
    fields=line.split()
    if 'FLOCK' not in fields:continue
    i=fields.index('FLOCK')
    dev=fields[i+4].split(':')
    if len(dev)!=3 or int(dev[-1])!=st.st_ino:continue
    if (int(dev[0],16),int(dev[1],16))!=(os.major(st.st_dev),os.minor(st.st_dev)):continue
    pid=int(fields[i+3])
    proc=Path('/proc')/str(pid)
    try:
        args=(proc/'cmdline').read_bytes().split(b'\0')
        worker_digest=None
        if b'-c' in args:
            program=args[args.index(b'-c')+1].decode('utf8','replace')
            try:
                tree=ast.parse(program)
                encoded=[x.value for x in ast.walk(tree) if isinstance(x,ast.Constant) and isinstance(x.value,str)]
                if len(encoded)==1:
                    worker_digest=hashlib.sha256(base64.b64decode(encoded[0],validate=True)).hexdigest()
            except (SyntaxError,ValueError):pass
        stat=(proc/'stat').read_text().split(') ',1)[1].split()
        fds=[]
        for p in (proc/'fd').iterdir():
            try:
                if p.resolve()==path:fds.append(p.name)
            except OSError:pass
        owners.append(dict(pid=pid,owner_uid=proc.stat().st_uid,ppid=int(stat[1]),start_tick=int(stat[19]),
            state=stat[0],wait_channel=(proc/'wchan').read_text().strip(),
            worker_digest=worker_digest,
            fds=fds,queued_wait='->' in fields,executable=os.readlink(proc/'exe')))
    except FileNotFoundError:pass
with path.open('a') as test:
    try:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB);available=True
    except BlockingIOError:available=False

import signal,time
if available:
    print(json.dumps(dict(recovered=True,already_free=True)))
else:
    assert len(owners)==2 and {a['queued_wait'] for a in owners}=={True,False}
    assert all(x['pid']==1912989 and x['pid']!=os.getpid() and x['start_tick']==243593249 and x['ppid']==1
        and x['owner_uid']==os.getuid()==1031 and x['wait_channel']=='locks_lock_inode_wait'
        and x['worker_digest']=='9ae2b25d00a208af881c3a5abf45bc53e61383e57235daacd32b596be06f5e83'
        and set(x['fds'])=={'3','4'} for x in owners)
    status=Path('/proc/1912989/stat').read_text().split(') ',1)[1].split()
    assert int(status[19])==243593249 and int(status[1])==1
    os.kill(1912989,signal.SIGTERM)
    acquired=False
    with path.open('a') as f:
        for _ in range(50):
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True;break
            except BlockingIOError:time.sleep(.1)
    assert acquired
    print(json.dumps(dict(recovered=True,orphan_rpc_pid=1912989,snapshot_lock_available=acquired)))

