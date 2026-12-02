from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));f=d.serial_ready;seen=set()
while f and id(f) not in seen:
 seen.add(id(f));cl=inspect.getclosurevars(f).nonlocals
 if f.__module__ in ('close_dispatch','unified_dispatcher') or 'short' in f.__module__:print(f.__module__,f(rows),inspect.getsource(f)[:1500])
 nxt=next((cl[k] for k in ['previous','previous_serial','prior_serial','old_serial','old','prior'] if k in cl and inspect.isfunction(cl[k])),None)
 if not nxt and f.__module__!='unified_dispatcher':print('end',f.__module__,list(cl),inspect.getsource(f)[:800])
 f=nxt

