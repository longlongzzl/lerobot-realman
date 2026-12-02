import json
from pathlib import Path
import subprocess
w=Path('/data-training/zz/claude_robot_rl/out/stack_pick_grasp95_cp211_resume_zz_20261201_r1')
q=w.parent/'dispatcher_ops16'
r=json.loads((q/(w.name+'.launch.json')).read_text())
l=json.loads(Path(r['lease']).read_text())
pid=l.get('worker_pid')
stats=[]
x=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=8)
for line in x.stdout.splitlines():
    p,m=(z.strip() for z in line.split(','))
    if p==str(pid): stats.append(int(m))
time=__import__('time')
files={}
for f in ('preflight_progress.json','REUSED_RESET_PREFLIGHT.json','NATIVE_PREFLIGHT.json','COUNTS.json','RESUME_INIT.json','resume.pt.json'):
    p=w/'artifacts'/f
    if p.exists():
        j=json.loads(p.read_text())
        files[f]={'age_seconds':round(time.time()-p.stat().st_mtime,1),'counters':{k:v for k,v in j.items() if k in {'rebuilds','completed','passed','control_attempts','step','iteration','next_iteration','optimizer_updates','model_steps','peak_mib','measured_peak_mib'}}}
print(json.dumps(dict(pid=pid, own_used_mib=sum(stats),guard_mib=r['guard_mib'],first_launch_elapsed_seconds=round(time.time()-r['start_time'],1),progress=files)))

