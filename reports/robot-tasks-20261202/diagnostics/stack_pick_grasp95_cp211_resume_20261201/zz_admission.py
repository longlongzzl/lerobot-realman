from pathlib import Path
import importlib.util, json, re, subprocess, sys
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(q))
s=importlib.util.spec_from_file_location('remote_dispatch_probe',q/'unified_dispatcher.py')
m=importlib.util.module_from_spec(s)
s.loader.exec_module(m)
rows=[json.loads(x) for x in (q/'queue.jsonl').read_text().splitlines() if x.strip()]
j=next(r for r in rows if r['id']=='stack_abs_retry_home_plus20m_zz_20261119_r1')
j={**j,'id':'stack_pick_grasp95_cp211_resume_zz_20261201_r1','cold_start_estimate_mib':21838,
   'measured_peak_mib':21838,'status':'queued','training_steps':14417920,'max_training_steps':14417920}
print('new_budget',m.new_budget(j), j.get('peak_mib'),j.get('budget_basis'),'serial',m.serial_ready(rows),'storage',m.storage_ok())
for name in ('serial_start.json','output_reservations.json'):
    f=q/name
    if f.exists():
        x=json.loads(f.read_text());print(name, str(x)[:500])
for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
    g,u,t,f,p=[x.strip() for x in l.split(',')]
    if int(g) in j['allowed_gpus']:
        import copy
        row=copy.deepcopy(j)
        others=[r for r in rows if r.get('gpu')==int(g) and r['status'] in ('running','starting')]
        try: print(g,p,m.admission(row,int(g),u,int(t),int(f),others))
        except Exception as e: print(g,repr(e))
for l in (q/'unified_dispatcher.py').read_text().splitlines():
    if ('a6_card' in l or 'held waiting' in l or 'diagCold' in l or 'output_reservation_bytes' in l or 'serial_ready(rows)' in l or 'def sps(' in l) and len(l)<380: print(l)

