"""Bounded actual-byte atomic I/O; no old inputs/weights are written."""
from pathlib import Path
import io,json,os,time,hashlib
import output_accounting as A
from process_control import identity
class IO:
 def __init__(self,spec):self.spec=spec;self.root=Path(spec['workdir'])/'artifacts';self.native=self.root/'native';self.number=0
 def emit(self,name,value,append=False):
  p=self.native/name;p.resolve().relative_to(self.root);raw=(json.dumps(value,allow_nan=False,sort_keys=True)+'\n').encode()
  if len(raw)>1048576:raise RuntimeError('bounded single JSON record1MiB')
  with A.io_lock(self.spec):
   error=A.reason(self.spec,A.snapshot(self.spec),incoming_artifacts=((len(raw)+4095)//4096)*4096+32768)
   if error:raise RuntimeError(error)
   if append:
    with p.open('ab') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   else:
    tmp=p.with_name(p.name+'.json-'+str(os.getpid())+'.tmp')
    with tmp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
 def save(self,name,state):
  import torch
  destination=self.native/name;destination.resolve().relative_to(self.root);self.number+=1;tmp=destination.with_name(destination.name+'.save-'+str(self.number)+'.tmp')
  with io.BytesIO() as buffer:
   torch.save(state,buffer);n=buffer.tell()
   if n>33554432:raise RuntimeError('full original model+Adam32MiB bound')
   v=os.statvfs(destination.parent)
   if v.f_bavail*v.f_frsize<((n+4095)//4096)*4096+32*1048576+32768:raise RuntimeError('actual work filesystem lacks atomic incoming checkpoint plus emergency')
   me=identity(os.getpid());intent=A.precharge_checkpoint(self.spec,destination,tmp,n,me['pid'],me['birth'])
   with buffer.getbuffer() as raw:
    digest=hashlib.sha256(raw).hexdigest()
    # Ordinary stdout may legitimately exceed the short-probe8MiB limit.
    # Exact serialized n<=32MiB was already checked and charged above; do not
    # change a process-wide RLIMIT while other log threads may write.
    with tmp.open('xb') as f:
     for start in range(0,n,1048576):f.write(raw[start:start+1048576])
     f.flush();os.fsync(f.fileno())
   with A.io_lock(self.spec):
    os.replace(tmp,destination);fd=os.open(str(destination.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    intent.update(status='complete',reserved_bytes=0,sha256=digest,finished=time.time());A.atomic(self.root/'.io/intent.json',intent)
    A.atomic(self.root/'.io/full_checkpoint.json',dict(intent,committed_destination=str(destination),committed_at=time.time(),model_step=state['model_step'],iteration=state['next_iteration']-1))
  return dict(path=str(destination),sha256=digest,bytes=n,model_step=state['model_step'],optimizer_steps=state['optimizer_steps'])
