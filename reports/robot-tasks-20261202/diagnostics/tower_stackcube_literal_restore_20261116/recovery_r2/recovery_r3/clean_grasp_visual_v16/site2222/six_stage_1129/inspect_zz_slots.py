import json,sys,subprocess,time,os
from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(q))
import unified_dispatcher as d
def smi(query,cols):
    return [[v.strip() for v in l.split(',')] for l in subprocess.check_output(['nvidia-smi','--query-'+query+'='+cols,'--format=csv,noheader,nounits']).decode().splitlines()]
cards=smi('gpu','index,uuid,memory.total,memory.free')
apps=smi('compute-apps','gpu_uuid,pid,used_memory')
rows={r['id']:r for r in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines())}
out=[]
for i,u,total,free in cards:
    residents=d.active_leases(int(i),u)
    known=set()
    for _,r in residents:
        for field in ('worker_pid','supervisor_pid'):
            if d.live(r.get(field)):known.update(d.proc_tree(r[field]))
    def identity(pid):
        try:
            b=Path('/proc')/pid
            argv=(b/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            return (b.stat().st_uid,os.getpgid(int(pid)),os.getsid(int(pid)),argv.split(' ')[:3])
        except (OSError,ValueError):return None
    ext=[(p,m,identity(p)) for uuid,p,m in apps if uuid==u and int(p) not in known]
    out.append(dict(g=i,free=free,own=[(r.get('task'),rows.get(r.get('task'),{}).get('require_empty_gpu')) for _,r in residents],external=ext))
pid=json.loads((q/'dispatcher.pid.json').read_bytes())
print(json.dumps(dict(cards=out,daemon=pid,cmd=(Path('/proc')/str(pid['pid'])/'cmdline').read_bytes().decode().replace('\0',' '),runtime_files=[p.name for p in q.iterdir() if any(x in p.name.lower() for x in ('reload','restart','service','daemon','config','launcher'))][:100],time=time.time())))
