from pathlib import Path
import json,shutil,sys
q=Path('/data4/py/claude_queue')
sys.path.insert(0,str(q))
import ops14c_dispatcher as d
work=Path('/data4/py/codex_tower_six_stage_contact_s1_2222_20261129_r3')
row=json.loads((work/'row.json').read_bytes())
states=[]
for gpu in row['allowed_gpus']:
    smi=['nvidia-smi','--id='+str(gpu)]
    uid,total,used,free,util=d.command(smi+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).strip().split(', ')
    accept=d.admission(dict(row),gpu,uid,int(total),int(free),[])
    procs=d.command(smi+['--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    states.append([gpu,int(used),int(util),bool(procs),str(accept)[:350]])
rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines()]
print(json.dumps(dict(storage_ok=d.storage_ok(),free_gb=shutil.disk_usage(work).free//10**9,gpus=states,active=[(x['id'],x.get('gpu')) for x in rows if x['status']=='running'])))
