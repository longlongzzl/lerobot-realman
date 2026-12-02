import os,subprocess,json,shutil,fcntl,time,sys
from pathlib import Path
q=Path('/myhome/lpy/claude_exp_7001/claude_queue')
sys.path.insert(0,str(q))
import unified_dispatcher as d
pid=json.loads((q/'dispatcher.pid.json').read_bytes())['pid']
f=(q/'dispatcher.lock').open('a')
try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locked=False;fcntl.flock(f,fcntl.LOCK_UN)
except BlockingIOError:locked=True
proc=Path('/proc')/str(pid)/'cmdline'
ps=subprocess.check_output(['ps','-eo','pid,etimes,args']).decode().splitlines()
print(json.dumps(dict(now=time.time(),uptime=Path('/proc/uptime').read_text(),pid=pid,owner=proc.read_bytes().replace(b'\x00',b' ').decode()[:250] if proc.exists() else None,lock_held=locked,processes=[l[:210] for l in ps if 'unified_dispatcher' in l or 'ops14c_dispatcher' in l],storage_ok=d.storage_ok(),diskFreeGiB=shutil.disk_usage(q).free//2**30,config={k:v for k,v in d.C.items() if k in ('host','lease_root','gpus','min_launch_interval_sec')},source=(q/'unified_dispatcher.py').read_text().splitlines()[-28:],uuid=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
