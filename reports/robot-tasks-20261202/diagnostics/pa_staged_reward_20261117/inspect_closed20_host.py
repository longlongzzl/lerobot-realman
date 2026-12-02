from pathlib import Path
import json,sys
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q));import unified_dispatcher as d
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()));print([(x['id'],x['status']) for x in rows if 'closed20' in x['id']])
print([(p.name,p.read_bytes()[-350:].decode(errors='replace')) for p in [q/'events.jsonl'] if p.exists()])

