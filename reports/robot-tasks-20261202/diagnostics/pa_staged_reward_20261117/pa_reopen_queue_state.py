from pathlib import Path
import json,sys
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(Q))
import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
print(d.serial_ready(rows),[(x['id'],x['status']) for x in rows if x['status'] in ('running','queued')][-12:])
p=Q/'serial_start.json'
print(p.read_text() if p.exists() else '-')

