from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
print(inspect.getsource(d.healthy_rounds)[:2500]); print(inspect.getsource(d._original_serial_ready))
for p in Q.glob('*.py'):
 if p.name not in ['unified_dispatcher.py','queue_worker.py','queue_qualify_teacher.py']:continue
 for l in p.read_text().splitlines():
  if 'healthy' in l:print(l[:400])

