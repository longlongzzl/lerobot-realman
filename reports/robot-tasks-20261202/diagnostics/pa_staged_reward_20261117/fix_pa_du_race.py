from pathlib import Path
import json,time,subprocess,re,fcntl
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');p=q/'unified_dispatcher.py'
helper="""def temporary_directory_size(path):
 result=subprocess.run(['du','-sB1',path],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=90,env=dict(os.environ,LC_ALL='C'))
 fields=result.stdout.strip().split()
 valid=len(fields)==2 and fields[0].isdigit() and fields[1]==path and pathlib.Path(path).is_dir()
 errors=result.stderr.splitlines()
 vanished_only=bool(errors) and all(line.startswith("du: cannot access '"+path+"/") and line.endswith("': No such file or directory") for line in errors)
 if valid and (result.returncode==0 or result.returncode==1 and vanished_only):
  return int(fields[0])
 raise subprocess.CalledProcessError(result.returncode or 1,result.args,output=result.stdout,stderr=result.stderr)

"""
with (q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 s=p.read_text();key="tmp_size=int(command(['du','-sB1','/dev/shm/zz_claude_tmp']).split()[0])";assert s.count(key)==1
 s=s.replace('def command(a):',helper+'def command(a):',1).replace(key,"tmp_size=temporary_directory_size('/dev/shm/zz_claude_tmp')")
 compile(s,str(p),'exec')
 backup=q/'unified_dispatcher.before_pa_du_race_20261201.py';assert not backup.exists();backup.write_bytes(p.read_bytes())
 temp=q/'unified_dispatcher.pa_tmp';temp.write_text(s);temp.replace(p)
# Exercise the error distinction without launching a simulation.
import ast
tree=ast.parse(s);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='temporary_directory_size')
import pathlib,types,os
class Fake:
 CalledProcessError=subprocess.CalledProcessError;PIPE=subprocess.PIPE
 def run(self,args,**kwargs):return types.SimpleNamespace(stdout=self.out,stderr=self.err,returncode=self.rc,args=args)
fake=Fake();ns=dict(subprocess=fake,pathlib=pathlib,os=os)
exec(compile(ast.Module(body=[node],type_ignores=[]),'test','exec'),ns);fn=ns['temporary_directory_size'];root='/dev/shm/zz_claude_tmp'
fake.out='123 '+root+'\n'
for rc,err,accept in [(0,'',True),(1,"du: cannot access '"+root+"/scipy-123': No such file or directory\n",True),(1,"du: cannot read directory '"+root+"/private': Permission denied\n",False),(2,'',False)]:
 fake.rc=rc;fake.err=err
 try:assert fn(root)==123;passed=True
 except subprocess.CalledProcessError:passed=False
 assert passed==accept
print(json.dumps(dict(patched=True,cases_passed=4,backup=str(backup))))

