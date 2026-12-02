from pathlib import Path
import json
B=Path('/data-training/zz/claude_robot_rl')
for d in [B/'out/claude_pa_home_20261105',B/'assets/reference7009',B/'out/pa_v9r_s3_telemetry640_20261109',B/'out/dispatcher_ops16']:
 print(d, [x.name for x in d.iterdir()][:45])
for j in [B/'out/dispatcher_ops16/config.json', B/'out/claude_pa_home_20261105/README.md']:
 if j.exists():print(j,j.read_text()[:2700])
q=B/'out/dispatcher_ops16/queue.jsonl'
rows=list(map(json.loads,q.read_bytes().splitlines())); a=[j for j in rows if 'pa_' in j['id']];print([(j['id'],j.get('status'),j.get('workdir')) for j in a[-8:]])

