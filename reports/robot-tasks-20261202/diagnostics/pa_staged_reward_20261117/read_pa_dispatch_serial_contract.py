from pathlib import Path
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
s=(Q/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(s):
 if 'serial_ready' in l or 'health.jsonl' in l:print(i,' '.join(s[i:i+5])[:600])

