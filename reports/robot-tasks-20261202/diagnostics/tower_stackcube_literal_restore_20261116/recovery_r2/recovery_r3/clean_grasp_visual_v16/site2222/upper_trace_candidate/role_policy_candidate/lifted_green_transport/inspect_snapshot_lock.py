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
print(json.dumps(dict(request_pid=os.getpid(),request_uid=os.getuid(),available=available,owners=owners)))
