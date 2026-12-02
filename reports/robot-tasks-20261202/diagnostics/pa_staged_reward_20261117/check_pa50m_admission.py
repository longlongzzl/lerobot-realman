from pathlib import Path
import json,sys,os,subprocess
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(Q))
import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));job=next(x for x in rows if x['id']=='pa_grasp_fresh50m_zz_20261126_r1')
print('state',job['status'],'serial ready',d.serial_ready(rows))
print([x['id'] for x in rows if x.get('status') in ['queued','running']][-20:])
print([(p.name,p.stat().st_mtime) for p in Q.glob('*log') if 'dispatcher' in p.name][-6:])
for line in d.command(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free','--format=csv,noheader,nounits']).splitlines():
 g,u,t,f=map(str.strip,line.split(','));ok,m=d.admission(dict(job),int(g),u,int(t),int(f),d.active_leases(int(g),u));print(g,ok,str(m)[:240])

