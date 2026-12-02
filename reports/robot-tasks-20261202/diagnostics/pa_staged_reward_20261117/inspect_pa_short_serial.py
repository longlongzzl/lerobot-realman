from pathlib import Path
p=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
s=(p/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(s):
 if l.startswith('def serial_ready('):print('\n'.join(s[i:i+24]))
print((p/'serial_start.json').read_text())

