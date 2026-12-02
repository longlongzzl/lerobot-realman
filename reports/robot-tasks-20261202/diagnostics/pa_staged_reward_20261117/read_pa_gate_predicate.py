from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()))
f=d.serial_ready
while f:
 cl=inspect.getclosurevars(f).nonlocals
 try: v=f(rows)
 except Exception as e:v=str(e)
 print(f.__module__,f.__code__.co_filename,f.__code__.co_firstlineno,v,[k for k in cl])
 if v is True:break
 f=cl.get('previous',cl.get('prior',None))
ls=(Q/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(ls):
 if 'RAM/storage admission' in l:print('\n'.join(ls[i-6:i+4]))

