from pathlib import Path
import json
base=Path('/myhome/lpy/claude_exp_queue_20261027')
name='eval_pick_home_liftshare_paired_7009_20261201_r1'
jobs=[json.loads(x) for x in (base/'claude_queue/queue.jsonl').read_text().splitlines() if x]
job=next((j for j in jobs if j['id']==name),None)
if not job: print(json.dumps({'status':'absent'}));raise SystemExit
r=Path(job['workdir']);p=r/'paired'
res={k:job.get(k) for k in ('id','status','reason','gpu','observed_peak_mib','exit_code','model_training_cap','short_total_evaluation_lane_controls','start_time')}
res['completed_roles']=sum((p/role/'HOLDOUT_ROLE_COMPLETE.json').exists() for role in ('parent','A','B'))
for role in ('parent','A','B'):
 path=p/role/'eval.log'
 if path.is_file():
  res[role+'_tail']=path.read_text(errors='replace').splitlines()[-9:]
if (r/'train.log').is_file():res['tail']=(r/'train.log').read_text(errors='replace').splitlines()[-14:]
if (p/'HOLDOUT_RESULT.json').is_file():res['result']=json.loads((p/'HOLDOUT_RESULT.json').read_text())
if 'result' in res:
 res['stages']={}
 for role in ('parent','A','B'):
  records=[json.loads(v) for v in (p/role/'HOME_RETURN_EVAL.jsonl').read_text().splitlines() if v.strip()]
  res['stages'][role]=[dict(seed=row['seed'],lane=v['lane'],times=v['first_tick'],e0=v['e_at_native_stable_rad'],e1=v['e_at_strict_lift_rad'],e2=v['e_at_end_rad'],held=v['strict_lift_end']) for row in records for v in row['lanes']]
print(json.dumps(res))

