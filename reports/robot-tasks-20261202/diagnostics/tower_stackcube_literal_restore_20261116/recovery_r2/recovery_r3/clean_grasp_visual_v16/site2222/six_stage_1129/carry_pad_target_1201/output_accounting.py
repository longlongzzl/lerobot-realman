"""Full new-work physical accounting and actual serialized checkpoint precharge."""
from pathlib import Path
import contextlib,json,os,stat,time
PAGE=4096
ARTIFACT_EMERGENCY=32*1048576
METADATA_TERMINAL=128*1024
IO_OVERHEAD=32*1024
def page_bytes(st,directory=False):
    return max(getattr(st,'st_blocks',0)*512,((st.st_size+PAGE-1)//PAGE)*PAGE,PAGE if directory else 0)
def one(path,links):
    p=Path(path);s=p.lstat()
    if stat.S_ISLNK(s.st_mode):
        if str(p) not in links or p.resolve()!=Path(links[str(p)]):raise RuntimeError('undeclared/changed link '+str(p))
        return page_bytes(s)
    if not (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)):raise RuntimeError('unexpected special file '+str(p))
    if stat.S_ISREG(s.st_mode) and s.st_nlink!=1:raise RuntimeError('hardlink in new work '+str(p))
    return page_bytes(s,stat.S_ISDIR(s.st_mode))
def tree(root,links,exclude=None):
    root=Path(root)
    if root.is_symlink() or root.resolve()!=root:raise RuntimeError('aliased work root')
    total=one(root,links)
    for current,dirs,files in os.walk(root,followlinks=False):
        for name in list(dirs):
            p=Path(current)/name
            if exclude is not None and p==Path(exclude):dirs.remove(name);continue
            total+=one(p,links)
            if p.is_symlink():dirs.remove(name)
        for name in files:total+=one(Path(current)/name,links)
    return total
def atomic(path,value):
    p=Path(path);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    data=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(str(p.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
@contextlib.contextmanager
def io_lock(c):
    import fcntl
    p=Path(c['workdir'])/'artifacts/.io/lock'
    with p.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)
def _snapshot_once(c):
    w=Path(c['workdir']);a=w/'artifacts';links=c['readonly_links']
    artifact=tree(a,links);metadata=tree(w,links,exclude=a)
    for p in c.get('external_metadata_paths',[]):
        pp=Path(p)
        try:pp.relative_to(w);raise RuntimeError('external metadata duplicates work accounting')
        except ValueError:pass
        if pp.exists():metadata+=one(pp,{})
    for root in c.get('external_metadata_directories',[]):
        if Path(root).exists():metadata+=tree(Path(root),{})
    # Original worker atomic temporaries for only this exact new ID.
    q=Path(c['queue'])
    metadata+=one(q,{})  # shared directory pages, not just its regular files
    for p in q.glob(c['id']+'.*.tmp'):metadata+=one(p,{})
    # Conservatively reserve three complete public-queue versions during CAS.
    # Runtime growth cannot silently invalidate the fresh Root reservation.
    shared_reserved=c.get('shared_queue_peak_reserved_bytes',0)
    if shared_reserved:
        shared_current=3*one(q/'queue.jsonl',{})
        metadata+=max(shared_reserved,shared_current)
    reserved=0;intent_path=a/'.io/intent.json'
    if intent_path.exists():
        intent=json.loads(intent_path.read_bytes())
        if intent.get('status')=='active':
            if intent['nonce']!=c['nonce']:raise RuntimeError('foreign IO reservation')
            if c.get('native_identity') and (intent['pid'],str(intent['birth']))!=(c['native_identity']['pid'],str(c['native_identity']['birth'])):raise RuntimeError('IO owner identity changed')
            temp=Path(intent['temporary'])
            temp.relative_to(a)
            materialized=one(temp,{}) if temp.exists() else 0
            reserved=max(0,intent['reserved_bytes']-materialized)
    return dict(artifacts_actual=artifact,metadata_actual=metadata,checkpoint_unmaterialized_reservation=reserved,artifacts_effective=artifact+reserved)
def snapshot(c):
    # The canonical supervisor atomically replaces its lease-owner metadata.
    # Rewalk the ENTIRE measurement if a listed path vanished before lstat.
    # Nothing is omitted: retain all original counters, reserves and limits.
    for attempt in range(3):
        try:
            return _snapshot_once(c)
        except FileNotFoundError:
            if attempt == 2:
                raise
            time.sleep(.01)

def reason(c,s,incoming_artifacts=0,incoming_metadata=0):
    if s['artifacts_effective']+incoming_artifacts+ARTIFACT_EMERGENCY>c['artifact_cap_bytes']:return 'artifact ceiling including serialized CP reservation and32MiB emergency'
    if s['metadata_actual']+incoming_metadata+METADATA_TERMINAL>c['metadata_cap_bytes']:return 'metadata ceiling including128KiB terminal reserve'
    return None
def precharge_checkpoint(c,destination,temporary,nbytes,pid,birth):
    pages=((nbytes+PAGE-1)//PAGE)*PAGE
    with io_lock(c):
        s=snapshot(c);error=reason(c,s,pages+IO_OVERHEAD)
        if error:raise RuntimeError(error)
        intent=dict(status='active',kind='torch.save actual serialized bytes',nonce=c['nonce'],pid=pid,birth=str(birth),destination=str(destination),temporary=str(temporary),serialized_bytes=nbytes,reserved_bytes=pages,started=time.time())
        atomic(Path(c['workdir'])/'artifacts/.io/intent.json',intent)
    return intent
