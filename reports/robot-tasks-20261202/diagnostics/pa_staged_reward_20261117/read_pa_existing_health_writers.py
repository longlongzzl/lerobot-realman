from pathlib import Path
Q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16')
for p in Q.glob('*.py'):
 for l in p.read_text(errors='ignore').splitlines():
  if any(x in l for x in ("'planned':","'actual':",'planned=','healthy=','"healthy":')) and ('actual' in l or 'healthy' in l) and ('actor' in l or 'kl' in l or 'planned' in l):print(p.name,l.strip()[:270])

