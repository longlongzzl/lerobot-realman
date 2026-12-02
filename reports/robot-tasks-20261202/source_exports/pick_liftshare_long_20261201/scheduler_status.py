from pathlib import Path
import json,subprocess,os
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
pidinfo=json.loads((q/'dispatcher.pid.json').read_text())
def cmd(pid):
 p=Path('/proc')/str(pid)/'cmdline'
 return p.read_bytes().decode('utf-8','replace').replace('\x00',' ')[:500] if p.exists() else None
found={}
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  s=cmd(p.name)
  if s and ('unified_dispatcher.py' in s or 'lease_queue' in s or 'pick_home_liftshare' in s) and ('--worker' not in s and 'train.py' not in s):found[p.name]=s
print(json.dumps(dict(last_pid=pidinfo,last_pid_command=cmd(pidinfo['pid']),matching=found,queue_files=[p.name for p in q.iterdir() if 'dispatch' in p.name and len(p.name)<60],recent_events=([(q/'events.jsonl').read_text().splitlines()[-1][:500]] if (q/'events.jsonl').exists() else []))))