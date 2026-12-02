from pathlib import Path
import json,sys,subprocess,hashlib
w=Path('/data4/py/codex_tower_open_plateau_ppo_s1_2222_20261130_r2')
q=Path('/data4/py/claude_queue');sys.path.insert(0,str(q))
import ops14c_dispatcher as d
s=json.loads((w/'LONG_SPEC.json').read_bytes())
r=json.loads((w/'row.json').read_bytes());p=json.loads((w/'CPU_READY.json').read_bytes())
assert p['ppo_numerics']['passed'] and p['open_plateau']['passed'] and d.verified(r)
g=[]
for i in (0,2):
    cmd=['nvidia-smi','--id='+str(i)]
    u,t,f,y,z=[v.strip() for v in d.command(cmd+['--query-gpu=uuid,memory.total,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits']).split(',')]
    apps=d.command(cmd+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    g.append([i,int(y),len(apps.splitlines()),bool(d.active_leases(i,u)),d.admission(dict(r),i,u,int(t),int(f),[])[0]])
print(json.dumps(dict(id=r['id'],ready=True,ppo_sha=s['effective_ppo_sha256'],cold=p['initial']['fresh_initializer'],gpus=g,lease_root=d.C['lease_root'])))
