from pathlib import Path
import json
w=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1')
print((w/'completed_serial_start.json').read_text()[:400])
for p in w.rglob('health.jsonl'):
 print(p,p.stat().st_mtime,p.read_text()[-1300:])

