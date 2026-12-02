from pathlib import Path
import json,sys,hashlib,fcntl,time,ast
base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
sys.path.insert(0,str(queue))
import unified_dispatcher as sched
s2=base/'pick_signed2_from_liftshare10m_3m_7009_20261202_r1'
s3=base/'pick_exact320_from_liftshare10m_7009_20261202_r1'
ex=base/'pick_home_liftshare_paired_7009_20261201_r1'
out=base/'pick_signed2_matched_3072k_eval_7009_20261202_r1'
name='eval_'+out.name
def rows():return [json.loads(x) for x in (queue/'queue.jsonl').read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
jobs={j['id']:j for j in rows()}
if name in jobs:
    print(json.dumps(dict(existing=name,state=jobs[name]['status'])));sys.exit(0)
if jobs['ours_'+s2.name]['status']!='completed':
    print(json.dumps(dict(waiting=True)));sys.exit(0)
assert jobs['ours_'+s2.name]['exit_code']==0
tmpl=next(j for j in jobs.values() if j['workdir']==str(ex))
assert tmpl['status']=='completed' and tmpl['model_training_cap']==0
original=ex/'paired'
f2,=list(s2.glob('runs/*/final_ckpt.pt'));f3,=list(s3.glob('runs/*/ckpt_76_success*.pt'))
data=json.loads((original/'HOLDOUT_PLAN.json').read_text())
ref=Path(data['reference'])
assert sha(s2/'parent_model.pt')==sha(s3/'parent_model.pt')=='370cc37312505ac17425e6621ea3207a4a0fdef96863f74d297a72932028650e'
assert sha(original/'holdout_entry.py')==data['frozen_entry_sha256']
assert data['seeds']==[942811,942812,942813]
seeds=[945620,945621,945622]
out.mkdir(exist_ok=True)
assert not (out/'train.log').exists()
for module in ['holdout_entry.py','install_holdout.py']:
    raw=(original/module).read_text()
    assert raw.count('942811, 942812, 942813')==1
    raw=raw.replace('942811, 942812, 942813',', '.join(map(str,seeds)))
    ast.parse(raw);(out/module).write_text(raw)
data.update(candidate=str(s2),seeds=seeds,comparison='parent, A dense stage3 at 3072000, B signed stage2 at 3072000',frozen_entry_sha256=sha(out/'holdout_entry.py'),command=[v.replace(str(original/'holdout_entry.py'),str(out/'holdout_entry.py')) for v in data['command']])
data['role_weights']={role:dict(path=str(p),sha256=sha(p),trained_steps=steps) for role,p,steps in [('parent',s2/'parent_model.pt',0),('A',f3,3072000),('B',f2,3072000)]}
(out/'HOLDOUT_PLAN.json').write_text(json.dumps(data,indent=2))
pins={n:sha(out/n) for n in ['HOLDOUT_PLAN.json','holdout_entry.py','install_holdout.py']}
keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','current_training_peak_pending','validated_rebuilds','evaluation_peak_covered','original_budget_steps','model_training_cap','segment_training_steps','model_total_iterations','parallel_envs','num_steps','num_minibatches','no_resume_from_foreign_checkpoint','guard_retry','automatic_retry','output_ceiling_bytes','optimizer_updates_per_iteration','short_total_evaluation_lane_controls','diagnostic_rollout_lane_controls')
row={k:tmpl[k] for k in keys if k in tmpl}
row.update(id=name,status='queued',task='Pick paired held-out parents and 3.072M stage 2 and 3 policies',task_version='pick-signed2-matched-eval',allowed_gpus=[1],preferred_gpu=1,require_empty_gpu=True,dependencies=[],command=[tmpl['command'][0],'-B','-u',str(out/'install_holdout.py'),'run',str(out)],env={'PYTHONDONTWRITEBYTECODE':'1'},workdir=str(out),log=str(out/'train.log'),supervisor_log=str(out/'supervisor.log'),transfer_manifest=pins,resume_checkpoint=str(out/'unused.pt'),max_runtime_seconds=1800,released_at=time.time(),measured_peak_mib=max(9000,tmpl['observed_peak_mib']))
assert row['short_total_evaluation_lane_controls']==92160 and row['model_training_cap']==0 and sched.verified(row) and sched.new_budget(row)
with (queue/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rec=rows();assert not any(j['id']==name for j in rec);sched.save_queue(rec+[row])
print(json.dumps(dict(job=name,state='queued',seeds=seeds,roles=data['role_weights'])))
