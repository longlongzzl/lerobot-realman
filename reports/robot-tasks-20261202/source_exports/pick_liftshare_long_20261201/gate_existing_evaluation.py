from pathlib import Path
import fcntl,json,sys
q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue');sys.path.insert(0,str(q))
import unified_dispatcher as sched
parent='ours_pick_home_liftshare_7009_20261201_r1'
child='eval_pick_home_liftshare_paired_7009_20261201_r1'
marker='Waiting for the verified final result of '+parent
with (q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 rows=[json.loads(l) for l in (q/'queue.jsonl').read_text().splitlines() if l.strip()]
 j=next(j for j in rows if j['id']==child);p=next(j for j in rows if j['id']==parent)
 receipt_path=q/(parent+'.result.json')
 result=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
 ok=(p.get('status')=='completed' and p.get('exit_code')==0) or (result.get('status')=='completed' and result.get('exit_code')==0)
 if j['status']=='queued':
  if j.get('hold_reason') not in (None,marker) or j['dependencies'] not in ([parent],[]): raise ValueError('Unexpected other dependency')
  if ok:
   assert len(list(Path(p['workdir']).glob('runs/*/final_ckpt.pt')))==1
   j['dependencies']=[];j.pop('hold_reason',None)
  else:
   assert j['dependencies']==[parent]
   j['hold_reason']=marker
  sched.save_queue(rows)
 print(json.dumps(dict(id=child,status=j['status'],parent_ready=ok,hold=j.get('hold_reason'),deps=j['dependencies'])))