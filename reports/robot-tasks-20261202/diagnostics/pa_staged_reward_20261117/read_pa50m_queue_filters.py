from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
a=(q/'unified_dispatcher.py').read_text().splitlines()
for i,l in enumerate(a):
 if "=='queued'" in l or '== "queued"' in l or l.startswith('def loop') or ('eligible' in l and 'def' in l):print('\n'.join(a[max(0,i-2):i+9]))

