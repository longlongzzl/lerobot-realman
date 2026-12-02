from pathlib import Path
import sys,json,inspect
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
f=d.serial_ready
while f:
 cl=inspect.getclosurevars(f).nonlocals
 nxt=next((cl[k] for k in ['previous','previous_serial','prior_serial','old_serial','old','prior'] if k in cl and inspect.isfunction(cl[k])),None)
 if nxt and not f(rows) and nxt(rows):print(f.__module__,inspect.getsource(f)[:2000]);break
 if not nxt:print('end',inspect.getsource(f)[:1300]);break
 f=nxt
m=json.loads((q/'serial_start.json').read_bytes());w=Path(m['workdir']);print('marker',m)
j=next(x for x in rows if x['id']==m['id']);print({k:j.get(k) for k in ['status','reason','supervisor_pid','worker_pid']})
for p in [w/'health.jsonl',w/'artifacts/health.jsonl',q/(j['id']+'.result.json')]:
 if p.exists():print(p.name,p.read_text()[-600:])

