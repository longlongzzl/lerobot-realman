"""Pinned process-local PhysX loader using an EXISTING shared read-only SO.

The pinned public enable_gpu() has no path/env argument. Its Linux load tail
is preserved below; only HOME resolution, mkdir and optional download are
replaced by explicit prevalidated dependency bytes. No dlopen happens at install.
No system source/library, HOME, symlink or large copy is changed.
"""
import pathlib,hashlib,struct,platform,ctypes
VERSION='105.1-physx-5.3.1.patch0'
SOURCE_SHA='5436d3cc399d79ba71d0b37f242ed6a9079c60f92458c7b51eb09f57a43173e8'
SO='/home/py/.sapien/physx/'+VERSION+'/libPhysXGpu_64.so'
SO_SHA='4c582a16509a71faf5592fe9708586dfcc7ab61ae932eabc1ddd81f290818706'
SO_BYTES=236705440

def digest(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()

def verify_library(spec):
 assert spec==dict(path=SO,bytes=SO_BYTES,sha256=SO_SHA,version=VERSION,loader_source_sha256=SOURCE_SHA,shared_existing_readonly=True)
 p=pathlib.Path(SO);s=p.lstat();assert not p.is_symlink() and p.is_file() and s.st_size==SO_BYTES
 with p.open('rb') as f:head=f.read(64)
 assert head[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<HH',head,16)==(3,62)
 assert digest(p)==SO_SHA
 return p

def install(physx,spec):
 assert platform.system()=='Linux' and digest(physx.__file__)==SOURCE_SHA
 assert physx.version()==VERSION and not physx.is_gpu_enabled(),'unexpected GPU activation before original constructor'
 path=verify_library(spec)
 original=physx.enable_gpu
 def enable_gpu_shared_readonly():
  if physx.is_gpu_enabled():return
  assert physx.version()==VERSION
  verify_library(spec)
  # Exact pinned resolver Linux tail, in exact order. These are called ONLY
  # by the later original BaseEnv constructor under a new Root native grant.
  ctypes.CDLL('libcuda.so',ctypes.RTLD_GLOBAL)
  ctypes.CDLL(str(path),ctypes.RTLD_LOCAL)
  physx._enable_gpu()
 physx.enable_gpu=enable_gpu_shared_readonly
 return dict(original=original,source_sha256=SOURCE_SHA,shared_SO=str(path),shared_SO_sha256=SO_SHA,shared_SO_bytes=SO_BYTES,install_GPU_calls=0,filesystem_writes=0,symlinks=0)
