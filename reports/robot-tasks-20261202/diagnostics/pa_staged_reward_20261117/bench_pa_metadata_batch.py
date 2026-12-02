from pathlib import Path
import json,os,time,sys,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2'
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==jid);w=Path(j['workdir']);a=w/'artifacts'
import tempfile,statistics
sys.path.insert(0,str(w));from support import atomic_json
with tempfile.TemporaryDirectory(dir=w/'tmp') as tmp:
 target=Path(tmp)/'budget.json';b=read(w/'BUDGET.json')
 for every in (1,16,32):
  t=time.monotonic()
  for tick in range(32):
   for k in ['training_attempted','training_completed']:
    b[k]+=16
    if every==1 or (tick+1)%every==0 and k=='training_completed':atomic_json(target,b)
  assert read(target)==b
  print(every,round(time.monotonic()-t,3))
print((w/'support.py').read_text().split('def restore_rng')[1][:550])

