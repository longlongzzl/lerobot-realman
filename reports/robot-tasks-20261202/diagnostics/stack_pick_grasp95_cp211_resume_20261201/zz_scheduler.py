from pathlib import Path
import json, subprocess
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
code=(q/'unified_dispatcher.py').read_text().splitlines()
for i,line in enumerate(code):
    if (line.startswith(('def tick(', 'def pump(', 'def choose(', 'def start(', 'def storage_ok(', 'def sched'))
       or any(x in line for x in ('event(', 'not serial_ready(rows)', 'requires a real', 'not load_ok', 'output_job_ok', 'not output_', 'active_leases(gpu,'))):
        print(f'{i+1}: {line[:240]}')
for f in sorted(q.iterdir()):
    if f.is_file() and (any(v in f.name for v in ('schedule','dispatch','heartbeat','daemon','status','external','guard')) and '.'+f.name.rsplit('.',1)[-1] in ['.json','.log','.pid']):
        print(f.name, f.stat().st_size)
print(subprocess.getoutput("ps -eo pid,etime,args | rg 'dispatcher_ops16/.+dispatcher|unified_dispatcher.*daemon' | cut -c1-210"))

