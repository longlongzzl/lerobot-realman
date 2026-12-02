from pathlib import Path
import json
b=Path('/myhome/lpy/claude_exp_queue_20261027')
q=b/'claude_queue'
out={}
for r in (b/'pick_liftshare_physical_home_scratch_7009_20261201_r1',b/'pick_home_liftshare_7009_20261201_r1'):
 d={}
 for f in ('INITIALIZATION.json','CPU_PREFLIGHT.json'):
  if (r/f).exists():
   v=json.loads((r/f).read_text())
   d[f]=v if f.startswith('INIT') else v['rc']
 path=r/'train.log'
 if path.exists():
  with path.open('rb') as h:
   size=h.seek(0,2);h.seek(max(size-14000,0))
   lines=h.read().decode('utf8','replace').splitlines()
   d['recent']=lines[-1][-170:]
   d['epoch']=next((l for l in reversed(lines) if l.startswith('Epoch:')),None)
 if (r/'PPO_UPDATES.jsonl').exists(): d['update']=json.loads((r/'PPO_UPDATES.jsonl').read_text().splitlines()[-1])
 out[r.name]=d
with (q/'events.jsonl').open('rb') as h:
 sz=h.seek(0,2);h.seek(max(sz-20000,0));e=h.read().decode('utf8','replace').splitlines()
 out['recent_queue_events']=[l[:320] for l in e[-5:]]
print(json.dumps(out))