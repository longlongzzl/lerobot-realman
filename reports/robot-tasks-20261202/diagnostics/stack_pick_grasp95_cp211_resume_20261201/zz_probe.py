from pathlib import Path
import importlib.util, inspect, json, sys
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(q))
s=importlib.util.spec_from_file_location('remote_dispatch_probe',q/'unified_dispatcher.py')
m=importlib.util.module_from_spec(s)
s.loader.exec_module(m)
rows=[json.loads(x) for x in (q/'queue.jsonl').read_text().splitlines() if x.strip()]
for n in ('admission','serial_ready','new_budget','verified'):
    obj=getattr(m,n,None)
    if obj: print(inspect.getsource(obj))
row=next(r for r in rows if r['id']=='stack_abs_retry_home_plus20m_zz_20261119_r1')
print(json.dumps({k:v for k,v in row.items() if k in ('env','workdir','command','diagnostic_smoke','kind','max_runtime_seconds','training_steps','status','cold_start_estimate_mib','allowed_gpus','guard_retry','automatic_retry','tier','preferred_gpu')}))
print([(r['id'],r['status'],r.get('gpu'),r.get('hold_reason')) for r in rows if r['status'] in {'running','starting','queued'} and not r.get('hold_reason')])

