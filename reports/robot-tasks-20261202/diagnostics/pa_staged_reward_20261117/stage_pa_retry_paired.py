import json,hashlib,os,shutil,sys,fcntl,subprocess
from pathlib import Path
B=Path('/data-training/zz/claude_robot_rl')
P=B/'out/pa_grasp_fresh50m_zz_20261126_r1'
W=B/'out/pa_retry_paired_20261127_r1'
Q=B/'out/dispatcher_ops16'
read=lambda f:json.loads(f.read_text())
def save(f,v):f.write_text(json.dumps(v,indent=2))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
W.mkdir()
os.link(P/'artifacts/latest.pt',W/'source.pt')
proof=sha(W/'source.pt')
runner="""from pathlib import Path
import subprocess,sys,json,time
w=Path(__file__).resolve().parent
for arm in ['control','repair']:
    p=w/arm
    print('START',arm,time.time(),flush=True)
    subprocess.run([sys.executable,'-Bu',str(p/'train.py')],cwd=str(p),check=True)
print('DONE',flush=True)
"""
(W/'run.py').write_text(runner)
replacement="""    # Only the next action after a physically confirmed miss receives feedback.
    pre=retry_latched.clone()
    jaw=(u.agent.controller.controllers['gripper'].qpos/.91).clamp(0,1)
    pair=info['grasp_bilateral_contact'].bool()
    contact=(torch.maximum(info['left_object_contact_force'],info['right_object_contact_force'])>=.01)|pair
    released=(jaw.min(1).values<.68)
    pre &= ~(contact|released|info['lift_ever'].bool())
    retry_cost=(a[:,7]+1.)*.5*pre.float()
    retry_samples+=int(pre.sum())
    if c['repair']: r=r-2.*retry_cost/6.
    empty=(info['finger_center_distance']<=.06)&(info['home_height']<=.01)&(~contact)&(~info['touching_table'].bool())&(jaw.min(1).values>=.8)&(~info['lift_ever'].bool())
    empty_streak=torch.where(empty,empty_streak+1,0)
    retry_latched=(pre|(empty_streak>=5))&(~info['lift_ever'].bool())
"""
# Qualify misses from post-action info and apply on the following transition.
for mode in ['control','repair']:
 A=W/mode;A.mkdir();(A/'artifacts').mkdir()
 (A/'runtime').symlink_to(P/'runtime',target_is_directory=True)
 for f in P.glob('*.py'):
  if f.name!='train.py':shutil.copyfile(f,A/f.name)
 s=(P/'train.py').read_text()
 def sub(old,new):
  global s
  assert s.count(old)==1,old
  s=s.replace(old,new)
 sub(' initial_digest=model_digest(agent.state_dict())',""" parent=real_torch_load(ROOT.parent/'source.pt',map_location=dev,weights_only=False)
 assert model_digest(parent['model'])==parent['model_digest']
 agent.load_state_dict(parent['model']);optimizer.load_state_dict(parent['main_optimizer']);roi_optimizer.load_state_dict(parent['roi_optimizer']);critic_optimizer.load_state_dict(parent['critic_optimizer'])
 restore_rng(parent['rng'],torch,np,random)
 initial_digest=model_digest(agent.state_dict())
 assert initial_digest==parent['model_digest']
 save('SOURCE.json',dict(iteration=parent['iteration'],controls=parent['training_completed'],model_digest=initial_digest))""")
 s=s.replace('from_scratch=True','from_scratch=False')
 sub('  obs,info=reset(210000+iteration', '  obs,info=reset(210000+parent["iteration"]+iteration')
 sub('  protected_contact_frames=0;',"""  retry_latched=torch.zeros(n,device=dev,dtype=torch.bool);empty_streak=torch.zeros(n,device=dev,dtype=torch.long);retry_samples=0
  protected_contact_frames=0;""")
 sub('   simple_reward_rows.append', '\n'.join(x[1:] for x in replacement.splitlines())+'\n   simple_reward_rows.append')
 sub('  health=dict(iteration=iteration,','  health=dict(retry_samples=retry_samples,iteration=iteration,')
 sub(' best=(-1,-1,-1)',' evaluate(0)\n best=(-1,-1,-1)')
 sub('   for seed in range(300101,300105):','   probe=[]\n   for seed in range(300101,300105):')
 sub('    for _ in range(320):','    commands=[];sigmas=[]\n    for _ in range(320):')
 sub("a=sample(o,i,True)[0];o,_,_,_,i=step(a,'evaluation')","a=sample(o,i,True)[0];commands.append(a[:,7].detach().cpu());sigmas.append(agent.current_action_std[:,7].detach().cpu());o,_,_,_,i=step(a,'evaluation')")
 sub("     cases.append(dict(lane,seed=seed", """     if lane['attempts'] and lane['attempts'][0]['failure']=='empty_close':
      t=lane['attempts'][0]['failure_tick'];end=min(320,t+40)
      if end>t:
       command=torch.stack(commands[t:end])[:,ix]
       std=torch.stack(sigmas[t:end])[:,ix]
       actual=torch.stack(attempt_observation_frames[t+1:end+1])[:,ix,-2:]
       probe.append(dict(seed=seed,tile=ix+1,t=t,target_fraction=float(((command+1.)*.5).mean()),min_command_fraction=float(((command+1.)*.5).min()),max_jaw_reopening=float((torch.stack(attempt_observation_frames)[t,ix,-2:]-actual).min(-1).values.max()),std=float(std.mean())))
     cases.append(dict(lane,seed=seed""")
 sub("stats=stats,lanes=cases)","stats=stats,lanes=cases,after_empty=probe)")
 sub("==50000000 and not loads","==c['training_steps'] and not loads")
 compile(s,'train.py','exec');(A/'train.py').write_text(s)
 c=read(P/'CONTRACT.json');c.update(training_steps=20480,iterations=4,eval_rounds=[4],repair=mode=='repair',wall_seconds=5400);save(A/'CONTRACT.json',c)
 budget={k:0 for k in read(P/'BUDGET.json') if k.endswith(('_attempted','_completed'))}
 budget.update(training_cap=20480,evaluation_cap=40960,physical_cap=61440,optimizer_cap=528)
 save(A/'BUDGET.json',budget)
 save(A/'INPUT_PINS.json',{str(f.relative_to(A)):sha(f) for f in list(A.glob('*.py'))+[A/'CONTRACT.json']})
env=read(P/'ENV.json')
env['TMPDIR']=str(W/'tmp');(W/'tmp').mkdir()
pins={str(f.relative_to(W)):sha(f) for f in [W/'source.pt',W/'run.py',*W.glob('*/*.py'),*W.glob('*/CONTRACT.json'),*W.glob('*/INPUT_PINS.json')]}
sys.path.insert(0,str(Q));import unified_dispatcher as d
j=dict(id=W.name,host='zz',task='paired short PPO after empty close',method='paired_continuation',kind='authorized-ours-PPO-fullstate',priority=10,priority_tier_requested=2,status='queued',dependencies=[],preferred_gpu=4,allowed_gpus=list(range(8)),workdir=str(W),artifact_path=str(W),command=[str(B/'envs/maniskill3/bin/python'),'-Bu',str(W/'run.py')],env=env,log=str(W/'train.log'),supervisor_log=str(W/'guard.log'),measured_peak_mib=11500,peak_mib=15000,output_ceiling_bytes=2*1024**3,max_runtime_seconds=7200,training_budget=40960,evaluation_budget=81920,authorization=dict(authorized=True,evidence='Investigate empty close regression, repair, paired short test on zz'),automatic_retry=False,guard_retry=False,auto_extend=False,resume_checkpoint=str(W/'repair/artifacts/latest.pt'),transfer_manifest=pins)
assert d.verified(j)
with (Q/'queue.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);rows=list(map(json.loads,(Q/'queue.jsonl').read_bytes().splitlines()));assert all(x['id']!=W.name for x in rows);rows.append(j);d.save_queue(rows)
print(json.dumps(dict(registered=W.name,parent_sha=proof)))
