from pathlib import Path
import sys,inspect,json
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
sys.path.insert(0,str(Q));import unified_dispatcher as d
print('marker',(Q/'serial_start.json').read_text()[:300] if (Q/'serial_start.json').exists() else None)
print(inspect.getsource(d.serial_ready)[:4000])
print(inspect.getsource(d._original_serial_ready)[:2500])
print((Q/'NEEDS_MAIN.json').read_text()[:800])

