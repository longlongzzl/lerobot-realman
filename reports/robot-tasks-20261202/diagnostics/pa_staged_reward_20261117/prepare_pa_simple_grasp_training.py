"""Prepare a bounded continuation with one physical grasp reward."""
import base64
from pathlib import Path

root=Path(__file__).resolve().parent
job='pa_simple_grasp_102k_7009_20261125_r1'
stage=r'''
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

base=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror')
P=base/'pa_home_critic_warm_short_7009_20261123_r2'
T=base/'pa_grasp_retry_short_7009_20261125_r2'
R=base/__JOB__
Q=Path('/myhome/lpy/claude_exp_queue_20261027/claude_queue')
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

assert shutil.disk_usage(base).free>5*1024**3
assert not (R/'INPUT_PINS.json').exists() and not (R/'artifacts/ONCE.json').exists()
assert sha(T/'resume_parent.pt')==sha(P/'artifacts/resume.pt')=='bc34b249b1f3064bc38bdb7538820039960edd78d6f5bf9ad422fbda907b04b7'
rows=[json.loads(l) for l in (Q/'queue.jsonl').read_text().splitlines() if l.strip()]
trial=next(x for x in rows if x['id']==T.name)
assert trial['status']=='completed' and trial['exit_code']==0 and read(Path(trial['lease']))['status']=='idle'
assert read(T/'artifacts/RESULT.json')['final']['lift']==14
pins=read(T/'INPUT_PINS.json')
assert all(sha(p)==h for p,h in pins.items())
assert all(x['id']!=R.name for x in rows)
R.mkdir(exist_ok=True); (R/'artifacts').mkdir(exist_ok=True); (R/'tmp').mkdir(exist_ok=True)
for path in pins:
    source=Path(path)
    if source.parent==T and source.name not in {'CONTRACT.json','CPU_PREFLIGHT.json'}:
        assert source.name not in {'run.log','queue_supervisor.log','BUDGET.json'}
        shutil.copyfile(source,R/source.name)
shutil.copyfile(T/'artifacts/initial_random.pt',R/'artifacts/initial_random.pt')
for name,payload in __PAYLOAD__:
    (R/name).write_bytes(base64.b64decode(payload))

worker=(T/'continuation_worker.py').read_text()
patches=read(T/'WORKER_PATCH_PLAN.json')
def patch(old,new):
    global worker
    assert worker.count(old)==1,old
    worker=worker.replace(old,new)
    patches.append([old,new])

def line(prefix):
    rows=[x for x in worker.splitlines() if x.startswith(prefix)]
    assert len(rows)==1,(prefix,len(rows))
    return rows[0]

def section(start,end,replacement):
    head=line(start)
    tail=line(end)
    a=worker.index(head)
    b=worker.index(tail,a+len(head))
    patch(worker[a:b+len(tail)],replacement+tail)

patch(" from pa_grasp_training import grasp_frame, classify_rollout, retry_policy_weights, clear_critic_first_moment",
      " from pa_grasp_training import grasp_frame, classify_rollout, clear_critic_first_moment\n from pa_simple_grasp_reward import environment_dense_reward\n hm.E.compute_dense_reward=environment_dense_reward")
patch(" from grip_root_hold_credit import opening_target_cost,policy_advantage,minibatch_weights,clipped_losses,validate_surrogate",
      " from grip_hold_credit import policy_advantage,minibatch_weights,clipped_losses,validate_surrogate")
old=line(' u=env.unwrapped;')
patch(old,old+"\n assert type(u).compute_dense_reward is environment_dense_reward")
patch(line(' last_info=None;credit_binding='),
      " reward_binding=dict(controls=0,training_controls=0,evaluation_controls=0,max_reward_error=0.,max_grip_target_error=0.,normalization_divisor=6.)")
patch("  nonlocal resource_time,last_info","  nonlocal resource_time")
section("  assert last_info is not None","  expected=torch.maximum(q_start", """  grip=u.agent.controller.controllers['gripper']
  assert grip.qpos.shape==(n,2) and torch.equal(grip.qpos,u.agent.robot.get_qpos()[:,grip.active_joint_indices])
  budget.before(kind,n);out=list(env.step(a));budget.after(kind,n);out[0]=augment(out[0],True)
  expected_grip=.455*(a[:,7:8]+1.)
  target_error=float((grip._target_qpos-expected_grip).abs().max())
  assert target_error<2e-7
  assert torch.equal(u.simple_reward_tick,u._elapsed_steps)
  reward_error=float((out[1]-u.simple_reward_raw/6.).abs().max())
  assert reward_error<2e-6 and bool(torch.isfinite(out[1]).all())
  reward_binding['controls']+=n
  reward_binding['training_controls' if kind=='train' else 'evaluation_controls']+=n
  reward_binding['max_reward_error']=max(reward_binding['max_reward_error'],reward_error)
  reward_binding['max_grip_target_error']=max(reward_binding['max_grip_target_error'],target_error)
  if reward_binding['controls'] in (16,320,5120) or reward_binding['controls']%1600==0:
   save('SIMPLE_REWARD_BINDING.json',reward_binding)
  attempt_observation_frames.append(grasp_frame(out[4],grip.qpos))
""")
old=line("  gc.collect();o,i=env.reset(")
patch("  nonlocal last_info\n"+old+"\n  last_info=i",old)
patch("      grip_open_cost=i['grip_open_cost_raw'].cpu().tolist(), lift_bonus=u.staged_reward_components['held_lift_bonus'].cpu().tolist(),policy_source='single_randomly_initialized_actor_all8'))",
      "      normalized_grasp_reward=r.cpu().tolist(),policy_source='single_actor_all8'))")
patch("  reference_distances=[];lift_credit_rows=[];stage_rows=[];arrays={};",
      "  reference_distances=[];simple_reward_rows=[];arrays={};")
patch(line("  held_frames=grasp_frames=lift_frames=strict_frames=0;"),
      "  held_frames=grasp_frames=lift_frames=strict_frames=0;reward_sum=0.")
patch(line("  empty_cost_frames=0;empty_cost_sum=0.;"),"  protected_contact_frames=0;single_contact_frames=0")
old=line("   phase_rows.append(phase_state")
section("   phase_rows.append(phase_state","   single_contact_frames+=",old.split(";lift_credit_rows",1)[0]+
        "\n   simple_reward_rows.append(u.simple_reward_inputs.cpu())\n   protected_contact_frames+=int(((info['left_object_contact_force']>=.01)|(info['right_object_contact_force']>=.01)).sum())\n")
old=line("  np.savez_compressed(value_diag/")
patch(old,old.replace("staged_reward_components=torch.stack(stage_rows).numpy(),held_lift_credit=torch.stack(lift_credit_rows).numpy(),",
                     "grasp_reward_inputs=torch.stack(simple_reward_rows).numpy(),"))
patch("  rs=torch.stack(rewards);vs=torch.stack(values);adv,returns=gae(torch,rs,vs,last)", """  lift_event_count=torch.stack(simple_reward_rows)[:,:,3].sum(0)
  assert bool((lift_event_count<=1).all()) and torch.equal(lift_event_count,info['lift_ever'].float().cpu())
  rs=torch.stack(rewards);vs=torch.stack(values);adv,returns=gae(torch,rs,vs,last)""")
section("  def reference_validator():","  def measure():","  current_guard=None\n")
patch("checked_step(roi_optimizer,roi_params,measure,.01,proposal_validator=reference_validator)",
      "checked_step(roi_optimizer,roi_params,measure,.01)")
patch("    pgweights=retry_policy_weights(value_weights,preheld_mb,retry_batch[ix].to(dev),c['retry_policy_weight'])",
      "    pgweights=value_weights")
section("      if result['accepted']:","    assert torch.isfinite(norm) and torch.isfinite(critic_norm)",
       "      return result\n")
patch("  assert health['peak_reference']['accepted'],health['peak_reference']\n  with (W/'health.jsonl').open('a') as f:f.write(json.dumps(health)+'\\n')",
      "  health['absolute_reference_monitor_only']=True\n  with (W/'health.jsonl').open('a') as f:f.write(json.dumps(health)+'\\n')")
patch(line("   mean_reward=reward_sum/batch_size,max_joint_reward_binding_error="),
      "   mean_reward=reward_sum/batch_size,max_reward_error=reward_binding['max_reward_error'],seconds=time.monotonic()-iteration_start,")
old=line("   gripper_mean=grip_mean,action_std=")
new=old.replace("return_reward_frames=return_frames,prelift_return_reward_frames=prelift_return_frames,return_joint_reward_mean=return_joint_sum/batch_size,stable_grasp_reward_without_lift_history=True,",
                "simple_grasp_reward=True,")
new=new.replace("empty_cost_frames=empty_cost_frames,empty_cost_raw_mean=empty_cost_sum/batch_size,empty_cost_normalized_mean=empty_cost_sum/batch_size/6,","").replace("empty_cost_contact_violations=0,","")
patch(old,new)
patch("grip_credit_binding=dict(credit_binding)","reward_binding=dict(reward_binding)")
for prefix in ["  save('ARM_BOUNDARY_BINDING.json',boundary_binding);", " final=evaluate('grasp_retry_dev64'"]:
    old=line(prefix)
    patch(old,old.replace("save('GRIP_OPEN_CREDIT_BINDING.json',credit_binding)","save('SIMPLE_REWARD_BINDING.json',reward_binding)"))
patch("staged_reward_binding_error=credit_binding['max_stage_reward_error']","simple_reward_binding_error=reward_binding['max_reward_error']")
old=line("   checks=dict(grip_credit_target_and_reward_binding=")
patch(old,"""   checks=dict(reward_binding=all(x['max_reward_error']<2e-6 for x in previous),
      actual_grip_target=reward_binding['max_grip_target_error']<2e-7,
      value_updates_accounted=all(x['critic_proposals']==64 and x['value_fit_engineering_passed'] for x in previous),
      KL_bounded=all(x['post_KL']<=.050001 for x in previous),
      PPO_surrogate_not_worsened=all(x['new_updates']==0 or x['accepted_PPO_improvement_min']>=-1e-7 for x in previous),
      ROI_frozen=all(x['ROI_frozen_during_PPO'] for x in previous))""")
patch("evaluate('periodic_lift_%04d'%iteration,[300101,300102,300103,300104])",
      "evaluate('periodic_grasp_%04d'%iteration,[300101,300102,300103,300104])")
patch("W/('GRASP_EVAL_PHYSICAL_%d.npz'%seed)",
      "W/('GRASP_EVAL_PHYSICAL_%s_%d.npz'%(label,seed))")
patch("save('GRASP_RETRY_EVAL.json',dict(metrics=out['grasp_retry'],lanes=retry_eval))",
      """save('GRASP_RETRY_EVAL_'+label+'.json',dict(label=label,metrics=out['grasp_retry'],
        training_completed=out['training_completed'],lanes=retry_eval))""")
old=line("  data['training_reward_stage']=c['training_reward_stage'];")
updated=old.split(";data['grip_open_credit']=",1)[0].replace('normal_acquire_first_then_same_actor_staged_HOME_v1','simple_grasp_single_reward_v1')
patch(old,updated)
assert all(x not in worker for x in ['opening_target_cost','u.staged_reward_components','u.home_reward_terms',
    'empty_close_cost','reference_validator','retry_policy_weights(','last_info','GRIP_OPEN_CREDIT_BINDING'])
compile(worker,'continuation_worker.py','exec')
(R/'continuation_worker.py').write_text(worker)
write(R/'WORKER_PATCH_PLAN.json',patches)

c=read(T/'CONTRACT.json')
entry=read(T/'GLOBAL_COST_BASELINE.json')['all_actual_entry']
c.update(checkpoint=str(R/'resume_parent.pt'),iterations=3062,curriculum='ordinary_empty_start',
    training_steps=entry['training_completed']+102400,model_full_rollout_training_steps=3062*5120,
    additional_training_steps=102400,periodic_iterations=[3046,3052],
    ordinary_evaluation_controls=61440,optimizer_cap=entry['optimizer_attempted']+2640,
    evaluation_cap=entry['evaluation_completed']+61440,physical_control_cap=entry['physical_completed']+163840,
    wall_seconds=7200,training_reward_stage='acquire',reward_version='v12_simple_physical_grasp',
    reward_sha256=sha(R/'pa_simple_grasp_reward.py'),
    reward_composition='One dense physical reward: reach, bilateral contact, 4cm lift progress, one-shot lift, table cost. Divide once by six.',
    reward_gate='Physical bilateral contact gates grasp and lift shaping. One success event per episode on a 10-control stable lift.',
    retry_policy_weight=1.0,absolute_reference_monitor_only=True,
    PPO_objective='Existing clipped objective and within-rollout 0.05 actor and 0.01 ROI KL. No extra failure weighting. Long-term fixed reference measured only.',
    qualification='Restore exact CP3042 then run one policy with the simplified grasp reward.',
    periodic_eval='Ordinary matched64 at 20480, 51200, and 102400 additional PPO controls.',
    budget_note='One bounded simple-grasp training run. 102400 train plus 61440 eval, no automatic extension or retry.')
write(R/'CONTRACT.json',c)
budget=dict(entry)
budget.update(training_cap=c['training_steps'],optimizer_cap=c['optimizer_cap'],
              evaluation_cap=c['evaluation_cap'],physical_cap=c['physical_control_cap'])
write(R/'BUDGET.json',budget)
write(R/'GLOBAL_COST_BASELINE.json',dict(all_actual_entry=entry,source=str(P),previous_short=str(T),
    additional_training=102400,additional_evaluation=61440,additional_physical=163840,old_costs_retained=True))
write(R/'CONTINUATION_DECISION.json',dict(source_cp=3042,final_cp=3062,training_controls=102400,
    eval_checkpoints=[3046,3052,3062],retries_in_same_episode=True,action_override=False,
    fixed_reference='measurement only',native_same_rollout_KL=[.05,.01]))

cpu=(T/'continuation_cpu.py').read_text()
old="c['reward_version']=='v10_acquire_retry_weights'"
assert cpu.count(old)==1
cpu=cpu.replace(old,"c['reward_version']=='v12_simple_physical_grasp'")
(R/'continuation_cpu.py').write_text(cpu)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',NO_ALBUMENTATIONS_UPDATE='1',PYTHONNOUSERSITE='1',TMPDIR=str(R/'tmp'))
python='/home/lpy/anaconda3/envs/maniskill3/bin/python'
app=base/'pa_home_splitclip_20261101'/'pick_anything_v11_contact_approach_20261018'
check=subprocess.run([python,'-B',str(R/'continuation_cpu.py'),str(R),str(P)],env=env,
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=110)
assert check.returncode==0,check.stderr[-5000:]
boot='import runpy,sys;sys.path[:0]=sys.argv[1:3];p=sys.argv[2]+"/check_pa_simple_grasp_training.py";sys.argv=[p,sys.argv[3]];runpy.run_path(p)'
check=subprocess.run([python,'-B','-c',boot,str(app),str(R),str(T/'artifacts')],env=env,
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=60)
assert check.returncode==0,check.stderr[-5000:]
native_check=json.loads(check.stdout.strip().splitlines()[-1])
proof=read(R/'CPU_PREFLIGHT.json')
assert native_check['passed'] and proof['passed']
proof['simple_integration']=native_check
proof['legacy_reward_paths_absent']=True
proof['runtime_inputs_pinned_from_verified_manifest']=True
write(R/'CPU_PREFLIGHT.json',proof)
new_pins={str(p):sha(p) for p in R.iterdir() if p.is_file() and p.name not in {'BUDGET.json','INPUT_PINS.json'}}
new_pins[str(R/'artifacts/initial_random.pt')]=sha(R/'artifacts/initial_random.pt')
assert all(Path(p).name not in {'BUDGET.json','run.log','queue_supervisor.log'} for p in new_pins)
write(R/'INPUT_PINS.json',new_pins)
print(json.dumps(dict(staged=True,root=str(R),proof=proof,pinned=len(new_pins),budget=budget)))
'''
files=['pa_simple_grasp_reward.py','check_pa_simple_grasp_training.py']
stage=stage.replace('__JOB__',repr(job)).replace('__PAYLOAD__',repr([(x,base64.b64encode((root/x).read_bytes()).decode()) for x in files]))
register=(root/'register_pa_grasp_retry_short_remote.py').read_text(encoding='utf-8')
for old,new in [
    ('pa_grasp_retry_short_7009_20261125_r2',job),
    ("proof['grasp_retry_training_fixture_passed']","proof['simple_integration']['passed']"),
    ('grasp retry CPU preflight','simple grasp CPU and archived event checks passed'),
    ('preferred_gpu=1','preferred_gpu=0'),
    ('max_runtime_seconds=2400','max_runtime_seconds=7200'),
    ("'physical_control_cap':40960,'optimizer_attempt_cap':528,'training_steps':20480,'wall_seconds':2400",
     "'physical_control_cap':163840,'optimizer_attempt_cap':2640,'training_steps':102400,'wall_seconds':7200"),
    ('先把抓取成功率提升一下，学到重抓','看看有没有bug 仔细检查 然后开训'),
    ('One CP3042 acquisition and retry short continuation, 20480 PPO controls and matched ordinary64 evaluation, no automatic extension',
     'One CP3042 simple-grasp training run, 102400 PPO controls and three matched ordinary64 evaluations'),
]:
    assert register.count(old)==1,old
    register=register.replace(old,new)
for name,text in [('stage_pa_simple_grasp_training_remote.py',stage),('register_pa_simple_grasp_training_remote.py',register)]:
    compile(text,name,'exec')
    (root/name).write_text(text,encoding='utf-8')

