from pathlib import Path
import json,sys
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
print(d.serial_ready(rows),[(x['id'],x['status'],x.get('reason')) for x in rows if x['status'] in ('running','queued')][-8:])
with (Q/'events.jsonl').open('rb') as f:f.seek(-5500,2);print(f.read().decode(errors='replace')[-1350:])

