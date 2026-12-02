from pathlib import Path
import json,sys,subprocess
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_closed20_batched_ledger_7009_20261130_r1'
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==jid)
w=Path(j['workdir']);out=w.parent/'pa_migrate_zz_20261130';out.mkdir()
code="""from pathlib import Path
import os,json,time,signal,tarfile,hashlib,traceback
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
jid='pa_closed20_batched_ledger_7009_20261130_r1'
j=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==jid)
w=Path(j['workdir']);a=w/'artifacts';out=w.parent/'pa_migrate_zz_20261130'
def save(d):(out/'STATUS.json').write_text(json.dumps(d))
try:
 cp=a/'latest.pt';ino=cp.stat().st_ino;save(dict(status='waiting_checkpoint',iteration=json.loads((a/'HEALTH.json').read_bytes())['iteration']))
 deadline=time.monotonic()+2400
 while cp.stat().st_ino==ino:
  assert time.monotonic()<deadline
  time.sleep(.2)
 lease=json.loads(Path(j['lease']).read_bytes());pid=lease['worker_pid']
 assert str(w/'train.py').encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\\0')
 os.link(cp,out/'source.pt')
 assert json.loads((a/'HEALTH.json').read_bytes())['training_completed']==json.loads((w/'BUDGET.json').read_bytes())['training_completed']
 os.kill(pid,signal.SIGTERM)
 while not (q/(jid+'.result.json')).exists():time.sleep(1)
 with tarfile.open(out/'migration.tar','w') as t:
  t.add(out/'source.pt',arcname='source.pt')
  for p in w.glob('*.py'):t.add(p,arcname=p.name)
  t.add(w/'CONTRACT.json',arcname='CONTRACT.json')
  t.add(w/'BUDGET.json',arcname='source_budget.json')
  for p in (w/'runtime').glob('*.py'):t.add(p,arcname='runtime/'+p.name)
  for p in (w/'runtime').glob('*.json'):t.add(p,arcname='runtime/'+p.name)
  for p in (w/'runtime/pick_anything_v11_contact_approach_20261018').iterdir():
   if p.suffix in ('.py','.json'):t.add(p,arcname='runtime/pick_anything_v11_contact_approach_20261018/'+p.name)
  for p in a.glob('eval_*.json'):t.add(p,arcname='artifacts/'+p.name)
  for n in ('health.jsonl','BEST.json','best.pt'):t.add(a/n,arcname='artifacts/'+n)
 save(dict(status='ready',sha256=hashlib.sha256((out/'migration.tar').read_bytes()).hexdigest(),bytes=(out/'migration.tar').stat().st_size))
except BaseException:save(dict(status='failed',trace=traceback.format_exc()));raise
"""
(out/'capture.py').write_text(code)
with (out/'capture.log').open('ab') as log:
 p=subprocess.Popen([sys.executable,'-B',str(out/'capture.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(p.pid)

