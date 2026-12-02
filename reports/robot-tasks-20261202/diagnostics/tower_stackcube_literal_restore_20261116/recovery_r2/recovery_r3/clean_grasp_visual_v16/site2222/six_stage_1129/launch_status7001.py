import json,time,subprocess
from pathlib import Path
q=Path('/myhome/lpy/claude_exp_7001/claude_queue')
job='ours_tower_open_plateau_ppo_s1_7001_20261130_r2'
rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines() if l.strip()]
def brief(r):
    return {k:r.get(k) for k in ('id','status','priority','allowed_gpus','gpu','hold_reason','start_time','measured_peak_mib')}
g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().splitlines()
paths=sorted([p for p in q.glob('*') if any(w in p.name.lower() for w in ('heart','state','dispatch','event','status','hold','pid','last_launch'))],key=lambda p:p.stat().st_mtime,reverse=True)[:12]
d={}
for p in paths:
    if p.suffix=='.json' and p.stat().st_size<10000:
        obj=json.loads(p.read_bytes())
        if isinstance(obj,dict):d[p.name]={k:v for k,v in obj.items() if isinstance(v,(int,bool,str)) and len(str(v))<200}
    elif p.suffix in ('.log','.jsonl'):
        with p.open('rb') as f:f.seek(max(p.stat().st_size-1600,0));d[p.name]=f.read().decode(errors='replace')[-1200:]
print(json.dumps(dict(time=time.time(),own=[brief(r) for r in rows if r['id']==job],active=[brief(r) for r in rows if r.get('status') in ('running','starting','queued')][-18:],gpus=g,files=[p.name for p in paths],events=d)))
