from pathlib import Path
import json,sys
q=Path('/data4/py/claude_queue')
sys.path.insert(0,str(q))
import ops14c_dispatcher as d
w=Path('/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3')
row=json.loads((w/'row.json').read_bytes())
out=[]
for g in range(8):
    cmd=['nvidia-smi','--id='+str(g)]
    u,total,used,free,util=[i.strip() for i in d.command(cmd+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).split(',')]
    apps=d.command(cmd+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    adm,details=d.admission(dict(row),g,u,int(total),int(free),[])
    out.append([g,int(used),int(util),len(apps.splitlines()),bool(d.active_leases(g,u)),g in row['allowed_gpus'],adm,details.get('reason')])
print(json.dumps(out))
