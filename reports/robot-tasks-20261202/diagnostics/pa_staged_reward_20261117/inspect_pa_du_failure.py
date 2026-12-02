from pathlib import Path
import json,sys,subprocess,inspect,datetime
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');w=q.parent/'pa_closed20_migrated_zz_20261130_r1';sys.path.insert(0,str(q));import unified_dispatcher as d
read=lambda p:json.loads(p.read_bytes());j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==w.name)
print('result',read(q/(w.name+'.result.json')))
print('guard',(w/'guard.log').read_text()[-2100:])
ls=(q/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(ls):
 if 'tmp_size' in l or "'/dev/shm/zz_claude_tmp'" in l:print(i,'\n'.join(ls[max(0,i-1):i+3]))
print('command',inspect.getsource(d.command)[:900])
print('gpu',subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader'))
print('leases1',d.active_leases(1,'GPU-34981d15-d4cf-c01a-6806-cf9ec6fad89d'))
print('cp', (w/'artifacts/latest.pt').stat().st_mtime)

