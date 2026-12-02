from pathlib import Path
import hashlib,json,sys,fcntl,os,shutil,time,subprocess
base=Path('/myhome/lpy/claude_exp_queue_20261027')
queue=base/'claude_queue'
sys.path.insert(0,str(queue))
import unified_dispatcher as scheduler
def records():
    return [json.loads(s) for s in (queue/'queue.jsonl').read_text().splitlines() if s.strip()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
jobs={j['id']:j for j in records()}
ref=jobs['ours_pick_signed2_from_liftshare10m_3m_7009_20261202_r1']
source=Path(ref['workdir'])
root=base/'pick_signed2_liftshare_continue_to10m_7009_20261202_r1'
job='ours_'+root.name
if job in jobs:
    print(json.dumps(dict(job=job,status=jobs[job]['status'])));sys.exit(0)
assert ref['status']=='completed' and ref['exit_code']==0
checkpoint=source/'runs'/(ref['id']+'_1')/'final_ckpt.pt'
digest=sha(checkpoint)
assert digest=='2387e4cb0f8f03a906385b91536a85ba4bb1b9a04799b5915a9d151b3ece94d2'
before=json.loads((source/'PPO_UPDATES.jsonl').read_text().splitlines()[-1])['step']
batch=ref['parallel_envs']*ref['num_steps']
rounds=(10000000-before+batch-1)//batch
budget=rounds*batch
assert (before,rounds,budget)==(3072000,170,6963200)
assert scheduler.storage_ok() and shutil.disk_usage(str(base)).free>5*1024**3
root.mkdir(exist_ok=True)
if any(root.iterdir()):
    assert (root/'STAGE_OWNER').read_text()==job and not (root/'train.log').exists()
(root/'STAGE_OWNER').write_text(job)
for name in ('cache','tmp','manifest','eval_arm_targets'):
    (root/name).mkdir(exist_ok=True)
for f in list(source.glob('*.py'))+[source/'env_config.json']:
    shutil.copyfile(str(f),str(root/f.name))
if not (root/'runtime').exists():
    shutil.copytree(str(source/'runtime'),str(root/'runtime'),symlinks=True)
shutil.copyfile(str(checkpoint),str(root/'parent_model.pt'))
assert sha(root/'parent_model.pt')==digest
plan=json.loads((source/'FINETUNE_PLAN.json').read_text())
plan.update(parent_sha256=digest,parent_path=str(checkpoint),new_ppo_steps=budget,
            source_job=ref['id'],control=ref['id'],previous_signed_steps=before,total_signed_steps=before+budget,
            segment_iterations=rounds,optimizer='fresh Adam; previous terminal stores model state only',
            evaluation='same fixed 32 scenes every 25 rounds and at completion, two extra seeds of 32 at completion; per-step arm targets and measured q during evaluation',
            target_trace='eval_arm_targets/*.npz; after each control step, target_q and actual_q for 7 joints, reference episode q_home, stable, clear; lane order matches HOME_RETURN_EVAL')
plan['historical_sha']['parent_model.pt']=digest
for name in ('FINETUNE_PLAN.json','LONG_PLAN.json'):
    (root/name).write_text(json.dumps(plan,indent=2))
f=root/'train.py'
s=f.read_text()
def edit(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
edit("PHASE = os.environ['FLEET_PHASE']","PHASE = os.environ['FLEET_PHASE']\nCONTINUATION = json.loads((HERE / 'FINETUNE_PLAN.json').read_text())")
edit('        self.tick = 0\n        self.q_home',"""        self.tick = 0
        self.arm_target = torch.empty(320, u.num_envs, 7, device=u.device)
        self.arm_actual = torch.empty_like(self.arm_target)
        self.arm_clear = torch.empty(320, u.num_envs, dtype=torch.bool, device=u.device)
        self.arm_stable = torch.empty_like(self.arm_clear)
        self.q_home""")
edit('        self.clear_run = torch.where(clear, self.clear_run + 1, 0)',"""        arm = u.agent.controller.controllers['arm']
        self.arm_target[tick-1].copy_(arm._target_qpos.detach())
        self.arm_actual[tick-1].copy_(u.agent.robot.get_qpos().detach()[:, :7])
        self.arm_clear[tick-1].copy_(clear)
        self.arm_stable[tick-1].copy_(stable)
        self.clear_run = torch.where(clear, self.clear_run + 1, 0)""")
edit('        keys = ("native_home_end",',"""        import numpy as np
        output = HERE / 'eval_arm_targets' / ('eval_%03d_seed_%d.npz' % (row['evaluation'], row['seed']))
        np.savez_compressed(output, target_q=self.arm_target.cpu().numpy(),
                            actual_q=self.arm_actual.cpu().numpy(), clear=self.arm_clear.cpu().numpy(),
                            stable=self.arm_stable.cpu().numpy(), q_home=self.q_home.cpu().numpy(),
                            cumulative_steps=row['cumulative_signed_steps'])
        keys = ("native_home_end",""")
edit("(count // 320 - 1) * EVAL_FREQ + 1,", "min((count // 320 - 1) * EVAL_FREQ, CONTINUATION['segment_iterations']) + 1,")
edit("            with Path(os.environ['FLEET_METRICS']).open('a') as f:","""            iteration = row['checkpoint_iteration']
            local_rounds = CONTINUATION['segment_iterations'] if iteration is None else iteration - 1
            row['cumulative_signed_steps'] = CONTINUATION['previous_signed_steps'] + local_rounds * 40960
            with Path(os.environ['FLEET_METRICS']).open('a') as f:""")
edit('return dict(schema=1, evaluation=row["evaluation"], seed=row["seed"],','return dict(schema=1, evaluation=row["evaluation"], seed=row["seed"], cumulative_signed_steps=row["cumulative_signed_steps"],')
compile(s,str(f),'exec')
f.write_text(s)
def relabel(v):
    return v.replace(str(source),str(root)).replace(ref['id'],job)
cmd=[relabel(v) for v in ref['command']]
i=cmd.index('--ppo.total_timesteps=3072000')
cmd[i]='--ppo.total_timesteps='+str(budget)
env={k:relabel(v) for k,v in ref['env'].items()}
assert '--ppo.learning-rate=0.00002' in cmd and '--ppo.target_kl=0.05' in cmd and '--ppo.checkpoint='+str(root/'parent_model.pt') in cmd
cpu="import torch,runpy;runpy.run_path('test_signed_archive.py');a=torch.load('parent_model.pt',map_location='cpu',weights_only=True);assert len(a)==60 and 'actor_logstd' in a and all(torch.is_tensor(v) and (not v.is_floating_point() or torch.isfinite(v).all()) for v in a.values());print('policy tensors:',len(a))"
check=subprocess.run([cmd[0],'-B','-c',cpu],cwd=str(root),env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')),stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
assert check.returncode==0,check.stderr[-2000:]
(root/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(status='pass',details=check.stdout)))
pins={str(p.relative_to(root)):sha(p) for p in list(root.iterdir())+list((root/'runtime').rglob('*.py')) if p.is_file()}
changes=[k for k in pins if (k.endswith('.py') or k=='env_config.json') and pins[k]!=ref['transfer_manifest'][k]]
assert changes==['train.py'] and pins['runtime/lerobot_sim2real/rl/ppo_rgb.py']==ref['transfer_manifest']['runtime/lerobot_sim2real/rl/ppo_rgb.py']
keys=('host','owner','method','seed','priority','priority_tier_requested','reference_only','validated_rebuilds','evaluation_peak_covered','parallel_envs','num_steps','num_minibatches','guard_retry','automatic_retry','output_ceiling_bytes','max_runtime_seconds','current_training_peak_pending','continuous_single_task','no_resume_from_foreign_checkpoint')
row={k:ref[k] for k in keys}
row.update(id=job,status='queued',task='PickCube signed stage from LiftShare, checkpoint continuation to cumulative 10.0352M',task_version=root.name,dependencies=[],allowed_gpus=[1],preferred_gpu=1,require_empty_gpu=True,command=cmd,env=env,workdir=str(root),log=str(root/'train.log'),supervisor_log=str(root/'supervisor.log'),transfer_manifest=pins,resume_checkpoint=str(root/'unused.pt'),released_at=time.time(),measured_peak_mib=ref['observed_peak_mib'],reference_peak_evidence=ref['id'],original_budget_steps=budget,model_training_cap=budget,segment_training_steps=budget,model_total_iterations=rounds,short_total_evaluation_lane_controls=(((rounds-1)//25+1)+3)*32*320)
assert scheduler.verified(row) and scheduler.new_budget(row)
with (queue/'queue.lock').open('a') as h:
    fcntl.flock(h,fcntl.LOCK_EX)
    rows=records()
    assert not any(x['id']==job for x in rows)
    scheduler.save_queue(rows+[row])
print(json.dumps(dict(job=job,status='queued',gpu=1,parent_sha256=digest,previous=before,new_steps=budget,total=before+budget,optimizer=plan['optimizer'],changed_source=changes,cpu=check.stdout.strip(),workdir=str(root))))
