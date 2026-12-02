from pathlib import Path
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
a=(q/'unified_dispatcher.py').read_text().splitlines()
i=next(i for i,l in enumerate(a) if "if j['status']=='queued':emit" in l);print('\n'.join(a[i-52:i+2]));print('\n'.join(a[-32:]))

