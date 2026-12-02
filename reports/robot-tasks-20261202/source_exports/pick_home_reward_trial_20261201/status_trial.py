from pathlib import Path
import json, hashlib
root=Path('/myhome/lpy/claude_exp_queue_20261027')
name='ours_pick_home_liftshare_7009_20261201_r1'
jobs=[json.loads(x) for x in (root/'claude_queue/queue.jsonl').read_text().splitlines() if x]
job=next((j for j in jobs if j['id']==name),None)
if not job: print(json.dumps({'status':'absent'}));raise SystemExit
r=Path(job['workdir'])
res={k:job.get(k) for k in ('id','status','reason','exit_code','gpu','observed_peak_mib','start_time','model_training_cap','stop_reason')}
def read(path):
 out=[]
 if path.is_file():
  for l in path.read_text().splitlines():
   try: out.append(json.loads(l))
   except ValueError:pass
 return out
u=read(r/'PPO_UPDATES.jsonl');res['updates']={'rounds':len(u),'actual':sum(v['actual'] for v in u),'planned':sum(v['planned'] for v in u)}
l=read(r/'HOME_EVAL_LANES.jsonl')
res['eval']=[{'seed':v['seed'],'iter':v['eval_iteration'],'held':sum(v['held']),'home':sum(v['home'])} for v in l]
rec=read(r/'HOME_RETURN_EVAL.jsonl')
res['instrumentation']={'rows':len(rec),'keys':list(rec[-1]) if rec else []}
from statistics import median
for point,lane,metrics in zip(res['eval'],l,rec):
    held=[e for e,h in zip(lane['errors'],lane['held']) if h]
    distances=[x['e_lift_minus_grasp_rad'] for x in metrics['lanes'] if x['e_lift_minus_grasp_rad'] is not None]
    point.update(held_median_l2=median(held) if held else None,
                 all_mean_capped=sum(min(e,3) if h else 3 for e,h in zip(lane['errors'],lane['held']))/32,
                 physical=metrics['counts'],lift_minus_grasp_median=median(distances) if distances else None)
p=r/'FINETUNE_INITIALIZATION.json'
if p.is_file():res['init']=json.loads(p.read_text())
p=r/'train.log'
if p.is_file():
 lines=p.read_text(errors='replace').splitlines();res['tail']=lines[-8:]
 res['last_epoch']=next((l for l in reversed(lines) if l.startswith('Epoch: ')),None)
if job.get('status') in ('completed','failed','held','stopped'):
 res['files']=[p.name for p in r.glob('*.json*')]
 res['lanes']=l;res['all_physical']=rec
 res['final_sha']=[hashlib.sha256(p.read_bytes()).hexdigest() for p in r.glob('runs/*/final_ckpt.pt')]
print(json.dumps(res))

