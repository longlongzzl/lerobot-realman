from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
print('serial_ready',d.serial_ready(rows),'marker',(Q/'serial_start.json').exists())
for l in (Q/'unified_dispatcher.py').read_text().splitlines():
 if 'RAM/storage admission' in l or 'mem()' in l or 'mem_available' in l or 'ram_frac' in l:print(l[:500])
print('live gate',(Q/'NEEDS_MAIN.json').read_text())
print('queued',[(j['id'],j['status']) for j in rows if j['status']=='queued'][-12:])
