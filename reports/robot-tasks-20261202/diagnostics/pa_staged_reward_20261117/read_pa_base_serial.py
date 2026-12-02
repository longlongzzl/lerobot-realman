from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));f=d.serial_ready
while f:
 cl=inspect.getclosurevars(f).nonlocals
 if f.__module__.startswith('ball') or 'old_serial' in cl or not cl or f.__module__=='unified_dispatcher':
  print(f.__module__,f.__code__.co_firstlineno,list(cl),f(rows),inspect.getsource(f)[:1700])
 f=next((v for k,v in cl.items() if callable(v) and k in ('previous','old_serial','prior')),None)

