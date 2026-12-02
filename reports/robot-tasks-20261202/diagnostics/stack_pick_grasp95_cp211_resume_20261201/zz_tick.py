from pathlib import Path
import json, subprocess
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
code=(q/'unified_dispatcher.py').read_text().splitlines()
for i in range(88,167):print(str(i+1)+':'+code[i])
for name in ['dispatcher.pid.json','serial_start.json','events.jsonl']:
    p=q/name
    print(name,p.stat().st_size)
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-4500))
        print(f.read().decode(errors='replace')[-3800:])
d=json.loads((q/'dispatcher.pid.json').read_text())
pid=next(d[k] for k in ('pid','dispatcher_pid') if k in d)
print(subprocess.getoutput(f'ps -p {pid} -o lstart,etime,stat,args'))

