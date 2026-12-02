"""One shared-window-admitted SSH; both Tower monitors and reviewed RPCs."""
from pathlib import Path
import os,json,time,datetime,subprocess,base64,shlex,threading,queue,uuid,hashlib
R=Path(__file__).parent;RPC=R/'rpc_2222';REG=Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031/connections.jsonl')
for n in['requests','responses']:(RPC/n).mkdir(parents=True,exist_ok=True)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def atomic(p,v):
 tmp=p.with_name(p.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.pending')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
 for attempt in range(40):
  try:os.replace(tmp,p);return
  except PermissionError:
   if attempt==39:raise
   time.sleep(.05)
def state(status,**kw):atomic(RPC/'CLIENT_STATE.json',dict(status=status,at=time.time(),local_pid=os.getpid(),automatic_reconnect=False,**kw))
def recent():
 t=time.time();rows=[]
 for line in REG.read_text(encoding='utf-8').splitlines():
  try:r=json.loads(line);age=t-datetime.datetime.fromisoformat(r['time']).timestamp()
  except(ValueError,KeyError):continue
  if r.get('host') in ('2222','zz') and 0<=age<600:rows.append(r)
 return rows
# Reserve at least two slots for other tasks; never reconnect automatically.
last=None
while True:
 count=len(recent());state('waiting_for_shared_connection_window',recent10min=count,reserve_other_tasks_slots=2)
 if count<8:break
 if count!=last:print(json.dumps(dict(waiting_shared20per10min=True,recent=count,new_SSH=0)),flush=True);last=count
 time.sleep(5)
worker='''import sys,json,base64,contextlib,io,traceback,hashlib,gc
print('__TOWER_READY__',flush=True)
for line in sys.stdin:
 try:
  q=json.loads(line)
  if q.get('close'):break
  raw=base64.b64decode(q['code_b64']);assert hashlib.sha256(raw).hexdigest()==q['sha256']
  out=io.StringIO();err=io.StringIO();rc=0
  with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
   try:exec(compile(raw,'<tower_owner_rpc>','exec'),{'__name__':'__main__','__file__':'<tower_owner_rpc>'})
   except SystemExit as stop:
    if stop.code not in (0,None):rc=1;traceback.print_exc()
   except BaseException:rc=1;traceback.print_exc()
  gc.collect()
  r=dict(id=q['id'],rc=rc,stderr=err.getvalue())
  try:r['data']=json.loads(out.getvalue())
  except ValueError:r['stdout']=out.getvalue()
  print('__TOWER_RPC__'+json.dumps(r,ensure_ascii=True),flush=True)
 except BaseException:traceback.print_exc();break
'''
bootstrap='import base64;exec(base64.b64decode('+repr(base64.b64encode(worker.encode()).decode())+'))'
proxy="/usr/bin/ssh -T -p 60119 -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=20 -o IdentitiesOnly=yes -i C:/Users/86156/.ssh/codex_zz_60119_ed25519 -o UserKnownHostsFile=D:/codex_project/机器人/.codex_known_hosts_zz60119 -W %h:%p zz@61.49.53.31"
a=['/usr/bin/ssh','-T','-C','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=25','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','-o','ProxyCommand='+proxy,'-p','2222','py@166.111.86.36','PYTHONDONTWRITEBYTECODE=1 python3 -u -B -c '+shlex.quote(bootstrap)]
cmd=['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(a)]
with REG.open('a',encoding='utf8') as f:
 for site in ['2222','zz']:f.write(json.dumps(dict(host=site,time=now(),script=str(Path(__file__).resolve()),persistent_one_connection=True,route='2222 via zz'))+'\n')
errfile=(RPC/'ssh_stderr.log').open('ab');p=subprocess.Popen(cmd,env=dict(os.environ,SHELL="/bin/bash"),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errfile,text=True,encoding='utf-8',bufsize=1)
lines=queue.Queue()
def reader():
 for line in p.stdout:lines.put(line)
 lines.put(None)
threading.Thread(target=reader,daemon=True).start()
def receive(timeout):
 value=lines.get(timeout=timeout)
 if value is None:raise RuntimeError('Persistent SSH closed; no automatic reconnect')
 return value.rstrip('\n')
def invoke(ident,raw):
 start=now();q=dict(id=ident,sha256=hashlib.sha256(raw).hexdigest(),code_b64=base64.b64encode(raw).decode())
 p.stdin.write(json.dumps(q)+'\n');p.stdin.flush();line=receive(420)
 if not line.startswith('__TOWER_RPC__'):raise RuntimeError('Unexpected sole relay response '+line[-200:])
 d=json.loads(line[len('__TOWER_RPC__'):]);assert d['id']==ident
 d.update(host='2222',started=start,finished=now(),persistent_connection=True,new_connection_for_this_operation=False)
 return d
started=time.monotonic()
try:
 if receive(45)!='__TOWER_READY__':raise RuntimeError('7001 relay bootstrap not ready')
 state('connected',ssh_pid=p.pid,new_SSH_connections=1);print('TOWER_2222_VIA_ZZ_CONNECTED',flush=True)
 while time.monotonic()-started<30*3600:
  for req in sorted((RPC/'requests').glob('*.json'),key=lambda x:x.stat().st_mtime):
   dest=RPC/'responses'/req.name
   if dest.exists():continue
   q=json.loads(req.read_bytes());assert q['id']==req.stem
   if dest.exists():continue
   source=Path(q['local_script']).resolve();assert source.is_relative_to(R.resolve())
   raw=base64.b64decode(q['code_b64']);assert hashlib.sha256(raw).hexdigest()==q['sha256']
   result=invoke(q['id'],raw);atomic(dest,result)
   print(json.dumps(dict(owner_RPC=q['id'],script=str(source),rc=result['rc'],new_SSH_connections=0)),flush=True)
  state('connected',ssh_pid=p.pid,new_SSH_connections=1,last_monitor=time.time());time.sleep(5)
except BaseException as e:
 state('failed',error=repr(e),ssh_pid=p.pid);raise
finally:
 try:p.stdin.write('{"close":true}\n');p.stdin.flush();p.stdin.close()
 except Exception:pass
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
 errfile.close()
