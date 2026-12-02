from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
s=(q/'unified_dispatcher.py').read_text().splitlines()
for a,b in [(208,221),(286,327),(51,90)]:print('\n'.join(s[a:b]))

