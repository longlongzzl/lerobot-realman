from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
f=d.serial_ready
while f:
 cl=inspect.getclosurevars(f).nonlocals
 print(f.__module__,f.__code__.co_firstlineno,list(cl))
 fs=[v for k,v in cl.items() if inspect.isfunction(v) and k!='sha']
 if len(fs)!=1:print(inspect.getsource(f)[:2000]);break
 f=fs[0]

