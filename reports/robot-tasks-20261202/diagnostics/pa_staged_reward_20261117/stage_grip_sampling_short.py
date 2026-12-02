import json,os,sys,shutil,hashlib,fcntl
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl')
Q=B/'out/dispatcher_ops16';P=B/'out/pa_retry_paired_20261127_r1';A=P/'repair'
W=B/'out/pa_retry_grip_sampling_20261128_r1'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
W.mkdir();(W/'artifacts').mkdir();(W/'tmp').mkdir()
(W/'runtime').symlink_to((A/'runtime').resolve(),target_is_directory=True)
for f in A.glob('*.py'):
 if f.name!='train.py':shutil.copyfile(f,W/f.name)
os.link(A/'artifacts/latest.pt',W/'source.pt')
s=(A/'train.py').read_text().replace("ROOT.parent/'source.pt'","ROOT/'source.pt'")
start=s.index(' evaluate(0)\n best=')
s=s[:start]+""" reports={}
 for tag,use_samples in [('mean',False),('sample',True)]:
  reports[tag]=evaluate(tag)
 assert budget.read()['evaluation_completed']==20480
 assert budget.read()['training_attempted']==budget.read()['optimizer_attempted']==0
 assert model_digest(agent.state_dict())==initial_digest
 save('RESULT.json',dict(stats=reports,seeds=[300101,300104],model=initial_digest,budget=budget.read()))
 env.close()
if __name__=='__main__':
 try:main()
 except BaseException:
  save('FAILURE.json',dict(traceback=traceback.format_exc()));raise
"""
s=s.replace("for seed in range(300101,300105):","for seed in [300101,300104]:\n    grip_rng=torch.Generator(device=dev);grip_rng.manual_seed(700000+seed)")
s=s.replace("a=sample(o,i,True)[0];commands.append","""a=sample(o,i,True)[0]
     if use_samples:
      z=torch.randn(n,device=dev,generator=grip_rng)
      a=a.clone();a[:,7]=torch.tanh(mu[0][:,7]+agent.current_action_std[:,7]*z)
     commands.append""")
s=s.replace("'eval_%05d.json'%iteration","'eval_%s.json'%iteration")
compile(s,'train.py','exec')
(W/'train.py').write_text(s)
c=read(A/'CONTRACT.json');c['wall_seconds']=3600;(W/'CONTRACT.json').write_text(json.dumps(c))
budget={k:0 for k in read(A/'BUDGET.json') if k.endswith(('_attempted','_completed'))}
budget.update(physical_cap=20480,evaluation_cap=20480,training_cap=0,optimizer_cap=0);(W/'BUDGET.json').write_text(json.dumps(budget))
pins={str(f.relative_to(W)):sha(f) for f in list(W.glob('*.py'))+[W/'CONTRACT.json',W/'source.pt']}
(W/'INPUT_PINS.json').write_text(json.dumps(pins))
pins['INPUT_PINS.json']=sha(W/'INPUT_PINS.json')
pr=read(Q/(P.name+'.launch.json'))
fields=['host','priority','priority_tier_requested','allowed_gpus','preferred_gpu','measured_peak_mib','output_ceiling_bytes','automatic_retry','guard_retry','auto_extend']
j={k:pr[k] for k in fields}
env=dict(pr['env'],TMPDIR=str(W/'tmp'))
j.update(id=W.name,task='paired frozen gripper sampling diagnosis',method='same learned Gaussian, mean vs sampled gripper',kind='authorized-frozen-policy-data-diagnostic',status='queued',dependencies=[],workdir=str(W),artifact_path=str(W),command=[str(B/'envs/maniskill3/bin/python'),'-Bu',str(W/'train.py')],env=env,log=str(W/'train.log'),supervisor_log=str(W/'guard.log'),peak_mib=15000,max_runtime_seconds=3600,training_budget=0,evaluation_budget=20480,authorization=dict(authorized=True,evidence='Paired short investigation of empty close regression'),resume_checkpoint=str(W/'NO_REPLAY'),transfer_manifest=pins)
sys.path.insert(0,str(Q));import unified_dispatcher as d
assert d.verified(j)
with (Q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));assert all(x['id']!=W.name for x in rows);rows.append(j);d.save_queue(rows)
print(json.dumps(dict(registered=W.name,weights=sha(W/'source.pt'))))
