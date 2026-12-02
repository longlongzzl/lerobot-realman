from pathlib import Path
import sys,json,subprocess,inspect
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
print(subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader'))
print('apps',subprocess.getoutput('nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader'))
print('leases',[(g,[(str(p),x.get('task'),x.get('worker_pid')) for p,x in d.active_leases(g,'')]) for g in range(8)])
print('serial',d.serial_ready(rows),'marker',(q/'serial_start.json').read_text())
print('running',[(j['id'],j.get('gpu')) for j in rows if j['status']=='running'])
print('admission',inspect.getsource(d.admission)[:1200])

