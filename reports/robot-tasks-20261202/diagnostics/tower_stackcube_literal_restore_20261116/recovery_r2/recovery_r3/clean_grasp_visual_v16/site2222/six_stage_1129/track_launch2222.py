import json,time,fcntl,os,subprocess
from pathlib import Path
q=Path('/data4/py/claude_queue')
w=Path('/data4/py/codex_tower_open_plateau_ppo_s1_2222_20261130_r2')
j=json.loads((w/'row.json').read_bytes())['id']
rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines()]
row=next(x for x in rows if x['id']==j)
logs={}
for p in (q/'events.jsonl',q/'ops14c_events.jsonl',q/'dispatcher.log',w/'artifacts/native.log',w/'artifacts/supervisor.log'):
    if not p.is_file():continue
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-900));logs[p.name]=f.read().decode(errors='replace')[-750:]
print(json.dumps(dict(at=time.time(),status=row['status'],gpu=row.get('gpu'),active=sum(x.get('status') in ('running','starting') for x in rows),pending=sum(x.get('status')=='queued' for x in rows),claim=(w/'GUARD_CLAIM.json').exists(),logs=logs)))
