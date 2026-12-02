from pathlib import Path
import sys,json
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
print(d.serial_ready(list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))));print((q/'serial_start.json').read_text())
