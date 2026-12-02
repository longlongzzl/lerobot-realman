from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));f=d.serial_ready
while f:
 cl=inspect.getclosurevars(f).nonlocals
 nxt=next((cl[k] for k in ['previous','previous_serial','prior_serial','old_serial','old','prior'] if k in cl and inspect.isfunction(cl[k])),None)
 if nxt and not f(rows) and nxt(rows):
  print(f.__module__,inspect.getsource(f)[:2400]);break
 f=nxt

