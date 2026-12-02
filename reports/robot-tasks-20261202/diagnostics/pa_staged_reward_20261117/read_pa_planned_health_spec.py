from pathlib import Path
import sys,inspect
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
for p in [Q/'unified_dispatcher.py',Q/'zz_dynamic_policy.py']:
 s=p.read_text().splitlines()
 for i,l in enumerate(s):
  if "'planned'" in l or "['healthy']" in l or 'healthy=' in l:print(p.name, i,l[:200])

