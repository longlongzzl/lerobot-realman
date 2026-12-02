import json, sys, subprocess, os, time
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(q))
import unified_dispatcher as d
job='ours_tower_red_center_distance_s1_zz_20261202_r1'
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
row=next(r for r in rows if r['id']==job)
cards=[]
for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).decode().splitlines():
    g,u,t,f=map(str.strip,line.split(','));g,t,f=map(int,(g,t,f))
    others=d.active_leases(g,u)
    test=dict(row,require_empty_gpu=False)
    ok,why=d.admission(test,g,u,t,f,others)
    cards.append(dict(g=g,free=f,others=[{k:v.get(k) for k in ('task','a6_card_class','status','worker_pid','supervisor_pid','peak_budget_mib','gpu_index')} for _,v in others],apps=d.gpu_apps(g) if hasattr(d,'gpu_apps') else None,allowed=ok,reason=str(why)[:600],budget=test.get('peak_mib'),card_class=test.get('a6_card_class')))
w=Path(row['workdir'])
out=dict(cards=cards,code=(q/'unified_dispatcher.py').read_text(), queue=[(j['id'], j['status'], j.get('gpu')) for j in rows if j['status'] in ('queued','running')],actual=row['status'],spec=json.loads((w/'LONG_SPEC.json').read_bytes()),entry=(w/'site_entry.py').read_text(), sourcepins=list(json.loads((w/'SOURCE_SHA256.json').read_bytes())),manifest=list(row['transfer_manifest']),config={k:v for k,v in d.C.items() if any(key in k for key in ('shared','empty','limit','peak','lease','interval','per_gpu'))})
print(json.dumps(out))
