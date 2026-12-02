"""Linux pidfd identity primitives. No signal by PID/name/group fallback."""
import os,signal,pathlib,select,time,json
P=pathlib.Path
def identity(pid):
 try:
  p=P('/proc',str(pid));s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(pid=pid,birth=s[19],state=s[0],ppid=int(s[1]),cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
 except (FileNotFoundError,ProcessLookupError):return None
def verified_fd(pid,birth):
 if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
  from pidfd_syscall_compat import install
  install()
 before=identity(pid);assert before and before['birth']==str(birth) and before['state']!='Z'
 fd=os.pidfd_open(pid);after=identity(pid)
 if not after or after['birth']!=str(birth):os.close(fd);raise RuntimeError('birth changed before pidfd acquisition')
 return fd
def send(fd,sig):signal.pidfd_send_signal(fd,sig)
def fd_exited(fd):
 p=select.poll();p.register(fd,select.POLLIN);return bool(p.poll(0))
def new_owned(C):
 """Find even reparented new children by private nonce; never old peer pairs."""
 result=[];needle=('TOWER_FULL_NONCE='+C['nonce']).encode()+b'\0';protected={(x['pid'],str(x['birth'])) for x in C['protected_processes']}
 for p in P('/proc').glob('[0-9]*'):
  try:
   if p.stat().st_uid!=os.getuid():continue
   env=(p/'environ').read_bytes()
   if needle not in env:continue
   roles=[v.split(b'=',1)[1] for v in env.split(b'\0') if v.startswith(b'TOWER_FULL_ROLE=')]
   if roles not in ([b'WORKER'],[b'NATIVE']):continue
   # GUARDIAN/RESUMER are excluded even from a worker's cleanup view.
   # Role is inherited at exec, not inferred from process parent/name.
   i=identity(int(p.name))
   if not i or i['state']=='Z' or i['pid']==os.getpid():continue
   assert (i['pid'],i['birth']) not in protected,'protected process inherited private nonce unexpectedly'
   # Canonical manager is allowed STOP/CONT only, never termination here.
   assert i['pid']!=C['manager']['pid']
   result.append(i)
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
 return result
def stop_new_owned(C,seconds=5):
 attempted=[]
 for sig,wait in ((signal.SIGTERM,seconds),(signal.SIGKILL,1)):
  for i in new_owned(C):
   try:fd=verified_fd(i['pid'],i['birth'])
   except (AssertionError,ProcessLookupError):continue
   try:send(fd,sig);attempted.append(dict(pid=i['pid'],birth=i['birth'],signal=int(sig)))
   except ProcessLookupError:pass
   finally:os.close(fd)
  end=time.monotonic()+wait
  while time.monotonic()<end and new_owned(C):time.sleep(.05)
 return dict(attempted=attempted,still_alive=new_owned(C))
