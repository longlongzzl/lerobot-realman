from pathlib import Path
import sys,json,subprocess
q=Path('/myhome/lpy/claude_exp_7001/claude_queue');sys.path.insert(0,str(q))
import unified_dispatcher as d
r=json.loads(Path('/myhome/lpy/claude_exp_7001/ours_tower_open_plateau_s1_7001_20261130_r1/row.json').read_bytes())
rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines()]
out=[]
for g in [2,3]:
    a=['nvidia-smi','--id='+str(g)]
    vals=subprocess.check_output(a+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().strip().split(',')
    uid,total,used,free,util=[v.strip() for v in vals]
    adm=d.admission(dict(r),g,uid,int(total),int(free),[])
    out.append(dict(gpu=g,used=used,util=util,lease=bool(d.active_leases(g,uid)),admission=str(adm)[:550],
        pending=[(x['id'],x['status']) for x in rows if x.get('status') in ('queued','running','starting') and x.get('allowed_gpus')==[g]][:7]))
print(json.dumps(dict(storage=d.storage_ok(),gpus=out)))

