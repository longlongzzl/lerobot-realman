from pathlib import Path
import json,subprocess,time
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
print(subprocess.run(['pgrep','-af','[u]nified_dispatcher.py'],stdout=subprocess.PIPE).stdout.decode()[:2200])
print([(p.name,int(time.time()-p.stat().st_mtime)) for p in sorted(Q.iterdir(),key=lambda p:-p.stat().st_mtime)[:15]])
for p in [Q/'events.jsonl',Q/'dispatcher.log']:
 if p.is_file():print(p.name,p.read_bytes()[-1800:].decode(errors='replace'))

