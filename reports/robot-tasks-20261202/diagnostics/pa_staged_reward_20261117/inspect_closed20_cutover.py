from pathlib import Path
import json,os,time,sys,hashlib
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_cp2262_recipe_closed20_scratch50m_7009_20261129_r2'
read=lambda p:json.loads(p.read_bytes())
rows=list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
j=next(x for x in rows if x['id']==jid);w=Path(j['workdir']);a=w/'artifacts'
import inspect
sys.path.insert(0,str(q));import unified_dispatcher as d
print('state',j['status'],read(a/'HEALTH.json')['iteration'],read(w/'BUDGET.json'))
print((w/'train.py').read_text().split(" def evaluate(iteration):")[0][-1050:])
print([x.name for x in a.iterdir() if x.suffix=='.pt']);print(read(a/'BEST.json'))
print([l[:250] for l in inspect.getsource(d.worker).splitlines() if any(k in l for k in ['stopping','SIGTERM','yield_seen','checkpoint=','p.poll()'])])
print('artifacts',os.stat(a/'latest.pt').st_mtime,'config',[(k,v) for k,v in read(w/'CONTRACT.json').items() if k in ['iterations','output_cap_bytes','wall_seconds']])

