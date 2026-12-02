"""Verified x86_64 Linux pidfd syscall binding; NO PID-only signal fallback."""
import os,signal,sys,pathlib,platform,hashlib,re,ctypes
HEADER='/usr/include/x86_64-linux-gnu/asm/unistd_64.h'
HEADER_SHA='698d4666c969b0b4d0bed328b4a4f3cab765ec1a9948e0f14751f0ce56d91535'
def install():
 assert sys.platform=='linux' and platform.machine()=='x86_64','reviewed ABI only'
 raw=pathlib.Path(HEADER).read_bytes();assert hashlib.sha256(raw).hexdigest()==HEADER_SHA
 numbers={k:int(v) for k,v in re.findall(r'^#define\s+(__NR_pidfd_open|__NR_pidfd_send_signal)\s+(\d+)\s*$',raw.decode(),re.M)}
 assert numbers=={'__NR_pidfd_open':434,'__NR_pidfd_send_signal':424}
 libc=ctypes.CDLL(None,use_errno=True);libc.syscall.restype=ctypes.c_long
 def checked(result):
  if result<0:
   e=ctypes.get_errno();raise OSError(e,os.strerror(e))
  return result
 def pidfd_open(pid,flags=0):
  assert type(pid) is int and pid>0 and flags==0
  return int(checked(libc.syscall(ctypes.c_long(numbers['__NR_pidfd_open']),ctypes.c_int(pid),ctypes.c_uint(0))))
 def pidfd_send_signal(pidfd,sig,siginfo=None,flags=0):
  assert type(pidfd) is int and pidfd>=0 and siginfo is None and flags==0
  checked(libc.syscall(ctypes.c_long(numbers['__NR_pidfd_send_signal']),ctypes.c_int(pidfd),ctypes.c_int(int(sig)),ctypes.c_void_p(0),ctypes.c_uint(0)))
 if not hasattr(os,'pidfd_open'):os.pidfd_open=pidfd_open
 if not hasattr(signal,'pidfd_send_signal'):signal.pidfd_send_signal=pidfd_send_signal
 return dict(header=HEADER,header_sha256=HEADER_SHA,numbers=numbers,PID_only_fallback=False)
