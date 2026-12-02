from pathlib import Path
import subprocess
import sys
import time
import json
d=Path(__file__).resolve().parent
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-p','2222','py@166.111.86.36']
rev=(sys.argv[1] if len(sys.argv)>1 else 'r1')
assert rev in ('r1','r2','r3','r4')
remote="""
from pathlib import Path
import json
q=Path('/data4/py')
a=q/'eval_pen_redo_audit_2222_20261201_r1'/'artifacts'
b=q/'pen_redo_grasp_20261201_REV'/'artifacts'
read=lambda p:json.loads(p.read_text()) if p.exists() else {}
p=read(b/'PROGRESS.json')
print(json.dumps(dict(audit=read(a/'PROGRESS.json').get('mode'),audit_finished=(a/'NATIVE_REPORT.json').is_file(),audit_error=read(a/'FAILURE.json'),learn_steps=p.get('steps'),learn_updates=p.get('updates'),held=p.get('held_ticks'),failure=read(b/'FAILURE.json'),done=read(b/'COMPLETED.json'),evaluations=sorted(f.name for f in b.glob('eval_*.npz')))))
""".replace('REV',rev)
last=None
while True:
    result=subprocess.run(ssh+['python3 -'],input=remote.encode(),capture_output=True)
    if result.returncode:
        print(result.stderr.decode(errors='replace')[:250],flush=True)
    else:
        line=result.stdout.decode().strip()
        if line!=last:
            print(time.strftime('%H:%M:%S'),line,flush=True)
            last=line
        v=json.loads(line)
        if v['failure'] or v['done'] or v['audit_error']:
            break
    time.sleep(45)
