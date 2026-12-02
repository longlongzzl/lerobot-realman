"""One shared visual PPO actor; normal and recorded-own-grasp training starts, ordinary evaluation always empty."""
import os,sys,time,json,gc,random,hashlib,traceback,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'runtime'
from support import atomic_json,sha,capture_rng,restore_rng
W=ROOT/'artifacts'
def save(name,data):atomic_json(W/name,data)
def model_digest(model):
 h=hashlib.sha256()
 for k,v in sorted(model.items()):
  h.update(k.encode());h.update(str(v.dtype).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

class Ledger:
 def __init__(self):
  self.path=ROOT/'BUDGET.json'
  self.state=json.loads(self.path.read_text())
  self.pending=0
 def read(self):
  return self.state.copy()
 def flush(self):
  atomic_json(self.path,self.state)
  self.pending=0
 def write(self,d):
  self.state=d
  self.state['updated']=time.time()
  self.pending+=1
  if self.pending>=32:self.flush()
 def before(self,kind,n):
  d=self.read();assert d['physical_attempted']+n<=d['physical_cap']
  if kind=='train':assert d['training_attempted']+n<=d['training_cap'];d['training_attempted']+=n
  else:assert d['evaluation_attempted']+n<=d['evaluation_cap'];d['evaluation_attempted']+=n
  d['physical_attempted']+=n;d['phase']=kind;self.write(d)
 def after(self,kind,n):
  d=self.read();d['physical_completed']+=n
  if kind=='train':d['training_completed']+=n
  else:d['evaluation_completed']+=n
  self.write(d)
 def before_update(self,role):
  d=self.read();assert d['optimizer_attempted']<d['optimizer_cap'];d['optimizer_attempted']+=1;d[role+'_attempted']+=1;self.write(d)
 def after_update(self,role):
  d=self.read();d['optimizer_completed']+=1;d[role+'_completed']+=1;self.write(d)

def gae(torch,rewards,values,last):
 advantage=torch.zeros_like(rewards);tail=torch.zeros_like(last)
 for t in reversed(range(len(rewards))):
  nxt=last if t==len(rewards)-1 else values[t+1]
  tail=rewards[t]+.99*nxt-values[t]+.99*.95*tail;advantage[t]=tail
 return advantage,advantage+values

def main():
 start=time.monotonic();c=json.loads((ROOT/'CONTRACT.json').read_text());pins=json.loads((ROOT/'INPUT_PINS.json').read_text());budget=Ledger()
 assert not (W/'ONCE.json').exists()
 with (W/'ONCE.json').open('x') as f:json.dump({'pid':os.getpid(),'time':time.time()},f)
 for p,h in pins.items():assert sha(ROOT/p)==h,('input changed',p)
 sys.path.insert(0,str(SOURCE));os.environ['STD_JSON_SHA256']='03e5d07d0ff61c835d843f5be514103df03ad83443fdb09cc9974f326cfa5c95'
 import numpy as np,torch
 import torch.nn.functional as F
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 random.seed(1);np.random.seed(1);torch.manual_seed(1)
 real_torch_load=torch.load
 loads=[]
 def forbid_load(*a,**k):
  loads.append(str(a[0]) if a else 'unknown');save('FORBIDDEN_LOAD.json',dict(attempts=loads));raise RuntimeError('Fresh training forbids checkpoint loading')
 torch.load=forbid_load
 import asset_cache,std_patch,importlib.util,runtime_audit
 hs=importlib.util.spec_from_file_location('fresh_home_patch',ROOT/'home_task.py');hm=importlib.util.module_from_spec(hs);hs.loader.exec_module(hm)
 from ppo_rgb_pick_anything_v1 import PPOArgs,get_infos,masks_from_infos,downsample_mask,_giou_loss,_stack_roi_bboxes_from_obs
 sys.path.insert(0,str(ROOT))
 from bounded_policy import analytic_kl,INITIAL_STD
 from phase_critic import phase_state
 from bilateral_grip_policy import BilateralGripAgent as Agent,append_bilateral_state
 from split_value_optimizer import is_critic,check_actor_clocks,checked_value_step
 from grip_drive_limit import install as install_grip_drive,assert_live as assert_grip_drive
 from pick_anything import PickAnythingAbsoluteRobot
 from arm_tracking_boundary import install as install_arm_boundary,assert_live as assert_arm_boundary
 from phase_update_audit import audit_update
 from safe_update import checked_step
 from scene_reset_boundary import SceneResetBoundary
 from priority_gradients import assign_task_priority

 from pa_grasp_training import grasp_frame, classify_rollout, clear_critic_first_moment
 environment_dense_reward=hm.reward_with_held_lift_bonus
 from pa_grasp_attempts import summarize as summarize_attempts
 from grip_root_hold_credit import opening_target_cost,policy_advantage,minibatch_weights,clipped_losses,validate_surrogate
 from return_start_bank import ReturnStartBank as OwnGraspBank
 import gymnasium as gym
 from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
 controller_variant=install_grip_drive(PickAnythingAbsoluteRobot,2.);select_boundary=install_arm_boundary(PickAnythingAbsoluteRobot,.1);controller_variant.update(transition_protocol_id=c['transition_protocol_id'],arm_target_tracking_error_limit=.1,arm_target_boundary=select_boundary('bounded01'));save('CONTROLLER_VARIANT.json',controller_variant)
 n=c['num_envs'];horizon=c['num_steps'];batch_size=n*horizon
 env=Flatten_Multi_RGBDObservationWrapper(gym.make('RM75PickAnything-v1',num_envs=n,obs_mode='rgb+segmentation',
  control_mode='pd_joint_target_delta_pos',sim_backend='physx_cuda',reconfiguration_freq=0,max_episode_steps=640,
  **std_patch.config_from_v22()),rgb=True,depth=False,state=True)
 u=env.unwrapped;u.reward_training_stage=c['training_reward_stage'];dev=u.device;sensor_binding=dict(reads=0,control_reads=0,physical_right_joint=9,actor_state_index=22,left_preserved_index=7,old22_preserved=True,max_right_error=0.,actor_state_width=23)
 assert type(u).compute_dense_reward is environment_dense_reward
 def augment(o,control=False):
  result=append_bilateral_state(o,u);sensor_binding['reads']+=n;sensor_binding['control_reads']+=n*int(control);assert torch.equal(result['state'][:,22],u.agent.robot.get_qpos()[:,9]);return result
 obs,info=env.reset(seed=1,options={'reconfigure':True});obs=augment(obs);assert_grip_drive(u,2.);assert_arm_boundary(u,'bounded01')
 assert obs['state'].shape==(n,23)
 # Construct random weights independently of how much RNG the asset loader used.
 random.seed(1);np.random.seed(1);torch.manual_seed(1)
 agent=Agent(PPOArgs().method,.2,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=5,device=dev,z_detach=0,
  private_dim=14,search_entropy=1,act_type=1,critic_use_pi=1,roi_keys=('gripper','object')).to(dev)
 agent.initialize_action_std()
 roi_net=agent.feature_net.extractors['rgb_0'].roi_predictor
 roi_params=list(roi_net.parameters());roi_ids={id(p) for p in roi_params}
 main_params=[p for name,p in agent.named_parameters() if id(p) not in roi_ids and not is_critic(name)]
 optimizer=torch.optim.Adam(main_params,lr=c['learning_rate'],eps=1e-5)
 roi_optimizer=torch.optim.Adam(roi_params,lr=c['learning_rate'],eps=1e-5)
 critic_params=[p for name,p in agent.named_parameters() if is_critic(name)]
 critic_optimizer=torch.optim.Adam(critic_params,lr=c['learning_rate'],eps=1e-5)
 assert len(critic_params)==8 and len(main_params)==37 and not ({id(p) for p in critic_params}&{id(p) for p in main_params})
 critic_ids={id(p) for p in critic_params};private_aux_params=[p for name,p in agent.named_parameters() if name.startswith('state_proj.')];private_aux_ids={id(p) for p in private_aux_params}
 actor_backbone=[p for p in main_params if id(p) not in critic_ids and id(p) not in private_aux_ids]
 main_named=[(name,p) for name,p in agent.named_parameters() if id(p) not in roi_ids and not is_critic(name)]
 assert not optimizer.state and not roi_optimizer.state and not critic_optimizer.state and not loads
 initial_digest=model_digest(agent.state_dict())
 save('INITIALIZATION.json',dict(from_scratch=True,seed=1,checkpoint_loads=loads,model_digest=initial_digest,
     optimizer_states=[len(o.state) for o in (optimizer,roi_optimizer,critic_optimizer)],training_controls=0))
 def enforce_policy_bounds():
  agent.enforce_action_std_bounds()
  with torch.no_grad():agent.feature_context_gate.weight.clamp_(.01,1.)
 def private(i):return get_infos('RM75PickAnything-v1',i)
 mu=[];agent.actor_mean.register_forward_hook(lambda m,i,o:mu.__setitem__(slice(None),[o]))
 def sample(o,i,deterministic=False):
  agent.set_critic_phase(phase_state(u,i))
  with torch.no_grad():
   a=agent.get_action(o,private_state=private(i),deterministic=deterministic,alpha=1.)
   dist=torch.distributions.Normal(mu[0],agent.current_action_std)
   return a,dist.log_prob(agent.inverse(a)).sum(-1)-agent.log_jacobian(agent.inverse(a)),agent.get_value(o,private(i)).flatten(),agent.current_action_std.detach().clone()
 resource_time=0.;boundary_binding=dict(passed=True,controls=0,max_target_formula_error=0.,max_tracking_target_gap=0.,clipped_frame_lanes=0,max_100Hz_physical_speed=0.,speed_exceeds_urdf_reference_frame_lanes=0,transition_protocol_id=c['transition_protocol_id'])
 attempt_observation_frames=[]
 reward_binding=dict(controls=0,training_controls=0,evaluation_controls=0,max_reward_error=0.,max_grip_target_error=0.,normalization_divisor=6.)
 last_info=None
 def step(a,kind):
  nonlocal last_info
  nonlocal resource_time
  assert a.shape==(n,8) and bool(torch.isfinite(a).all())
  assert time.monotonic()-start<c['wall_seconds']-60
  if time.monotonic()-resource_time>10:
   assert sum(p.stat().st_size for p in W.iterdir() if p.is_file())<c['output_cap_bytes']
   assert shutil.disk_usage(ROOT).free>2*1024**3;resource_time=time.monotonic()
  arm=u.agent.controller.controllers['arm'];q_start=u.agent.robot.get_qpos()[:,:7].clone();old_target=arm._target_qpos.clone()
  grip=u.agent.controller.controllers['gripper']
  assert grip.qpos.shape==(n,2) and torch.equal(grip.qpos,u.agent.robot.get_qpos()[:,grip.active_joint_indices])
  preheld=last_info['home_reward_hold'].bool().clone();q_grip=grip.qpos.clone()
  budget.before(kind,n);out=list(env.step(a));budget.after(kind,n);out[0]=augment(out[0],True)
  expected_grip=.455*(a[:,7:8]+1.)
  target_error=float((grip._target_qpos-expected_grip).abs().max())
  assert target_error<2e-7
  effective=u.staged_reward_components
  expected_raw=effective['acquisition']-effective['reach_removed']+sum(u.home_reward_terms.values())
  reward_error=float((out[1]-expected_raw/6.).abs().max())
  assert reward_error<2e-5 and all(bool((x==0).all()) for x in u.home_reward_terms.values())
  out[1]=out[1]+opening_target_cost(preheld,q_grip,grip._target_qpos)/6.
  last_info=out[4]
  reward_binding['controls']+=n
  reward_binding['training_controls' if kind=='train' else 'evaluation_controls']+=n
  reward_binding['max_reward_error']=max(reward_binding['max_reward_error'],reward_error)
  reward_binding['max_grip_target_error']=max(reward_binding['max_grip_target_error'],target_error)
  if reward_binding['controls'] in (16,320,5120) or reward_binding['controls']%1600==0:
   save('SIMPLE_REWARD_BINDING.json',reward_binding)
  attempt_observation_frames.append(grasp_frame(out[4],grip.qpos))
  expected=torch.maximum(q_start-.1,torch.minimum(q_start+.1,old_target+.04*a[:,:7]));binding_err=float((expected-arm._target_qpos).abs().max());gap=float((arm._target_qpos-q_start).abs().max());assert binding_err<5e-7 and gap<.100001
  boundary_binding['controls']+=n;boundary_binding['max_target_formula_error']=max(boundary_binding['max_target_formula_error'],binding_err);boundary_binding['max_tracking_target_gap']=max(boundary_binding['max_tracking_target_gap'],gap);boundary_binding['clipped_frame_lanes']+=int((arm._antiwindup_clip_amount>0).any(-1).sum())
  if boundary_binding['controls']%800==0:save('ARM_BOUNDARY_BINDING.json',boundary_binding)
  assert not bool(out[3].any()),'unexpected time limit inside declared320-step episode'
  assert len(u.motion_positions)==u._sim_steps_per_control==5 and bool(torch.isfinite(u.motion_peak).all()),'physical motion sampling incomplete'
  boundary_binding['max_100Hz_physical_speed']=max(boundary_binding['max_100Hz_physical_speed'],float(u.motion_peak.max()));boundary_binding['speed_exceeds_urdf_reference_frame_lanes']+=int((u.motion_peak>3.14).sum())
  # Like the original no-partial-reset recipe, ignore success terminations and
  # retain physical state until this full episode ends. There is no auto-reset wrapper.
  return out
 starts=[]
 scenes=0
 closed_ids=[]
 def reset(seed,reconfigure,tag):
  nonlocal scenes,closed_ids,last_info
  closed_ids=[]
  if tag=='train':
   quota=(scenes+n)//5-scenes//5
   closed_ids=random.Random(192208+seed).sample(range(n),quota)
   scenes+=n
  u.closed_start_lanes=closed_ids
  gc.collect();o,i=env.reset(seed=seed,options={'reconfigure':reconfigure});o=augment(o);assert_grip_drive(u,2.);assert_arm_boundary(u,'bounded01');assert o['state'].shape==(n,23) and torch.equal(o['state'][:,8:15],u.agent.controller.controllers['arm']._target_qpos)
  jaws=u.agent.controller.controllers['gripper'].qpos
  expected=torch.zeros_like(jaws)
  expected[closed_ids]=.91
  assert torch.allclose(jaws,expected,atol=.02),('jaw reset',closed_ids,jaws)
  assert torch.allclose(o['state'][:,[7,22]],expected,atol=.02)
  last_info=i
  if tag=='train':
   save('RESET.json',dict(training_scenes=scenes,closed_total=scenes//5,seed=seed,closed_lanes=closed_ids,jaws=jaws.detach().cpu().tolist()))
  attempt_observation_frames.clear()
  attempt_observation_frames.append(grasp_frame(i,u.agent.controller.controllers['gripper'].qpos))
  return o,i

 def checkpoint(iteration,name):
  budget.flush()
  data=dict(iteration=iteration,training_completed=budget.read()['training_completed'],budget=budget.read(),
      model=agent.state_dict(),main_optimizer=optimizer.state_dict(),roi_optimizer=roi_optimizer.state_dict(),
      critic_optimizer=critic_optimizer.state_dict(),rng=capture_rng(torch,np,random),initial_model_digest=initial_digest,
      model_digest=model_digest(agent.state_dict()),from_scratch=True)
  tmp=W/(name+'.part');torch.save(data,tmp);tmp.replace(W/name)
 def evaluate(iteration):
  rng=capture_rng(torch,np,random);cases=[];agent.eval()
  try:
   for seed in range(300101,300105):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o,i=reset(seed,True,'eval_fixed')
    for _ in range(320):
     a=sample(o,i,True)[0];o,_,_,_,i=step(a,'evaluation')
    lanes,_=classify_rollout(attempt_observation_frames)
    for ix,lane in enumerate(lanes):
     cases.append(dict(lane,seed=seed,tile=ix+1,model_id=str(u.visdex_model_ids[ix])))
   budget.flush()
   stats=summarize_attempts(cases)
   save('eval_%05d.json'%iteration,dict(iteration=iteration,training_completed=budget.read()['training_completed'],stats=stats,lanes=cases))
   return stats
  finally:restore_rng(rng,torch,np,random)
 best=(-1,-1,-1,-1)
 resume=real_torch_load(ROOT/'source.pt',map_location='cpu',weights_only=False)
 assert resume['from_scratch']
 initial_digest=resume['initial_model_digest']
 assert resume['training_completed']==budget.read()['training_completed']==resume['iteration']*5120
 assert resume['budget']==budget.read()
 agent.load_state_dict(resume['model'])
 assert model_digest(agent.state_dict())==resume['model_digest']
 for opt,key in [(optimizer,'main_optimizer'),(roi_optimizer,'roi_optimizer'),(critic_optimizer,'critic_optimizer')]:
  opt.load_state_dict(resume[key])
  assert len(opt.state)==len(resume[key]['state'])
  states=list(opt.state_dict()['state'].values())
  for actual,expected in zip(states,resume[key]['state'].values()):
   assert actual.keys()==expected.keys()
   for k,v in actual.items():
    assert torch.equal(v.detach().cpu(),expected[k].detach().cpu()) if torch.is_tensor(v) else v==expected[k]
 restore_rng(resume['rng'],torch,np,random)
 scenes=resume['iteration']*n
 best=tuple(json.loads((W/'BEST.json').read_text())['rank'])
 save('RESUMED.json',dict(iteration=resume['iteration'],model_digest=resume['model_digest'],optimizer_states=[len(o.state) for o in (optimizer,roi_optimizer,critic_optimizer)],training_completed=resume['training_completed'],random_states_restored=True))
 first_iteration=resume['iteration']+1
 del resume
 for iteration in range(first_iteration,c['iterations']+1):
  agent.eval();iteration_start=time.monotonic()
  horizon=min(320,(c['training_steps']-budget.read()['training_completed'])//n);batch_size=n*horizon
  assert batch_size>0 and batch_size%640==0
  obs,info=reset(210000+iteration,True,'train')
  reference_distances=[];simple_reward_rows=[];arrays={};actions=[];logps=[];values=[];rewards=[];privs=[];masks=[];behavior_means=[];behavior_stds=[];phase_rows=[];initial_pair_count=int(info['grasp_bilateral_contact'].sum())
  for p in roi_params:p.requires_grad_(False)
  held_frames=grasp_frames=lift_frames=strict_frames=0;reward_sum=0.
  distance_sum=0.;minimum_distance=100.;near_frames=table_frames=0;closed_sum=0.;speed_sum=raw_speed_sum=0.
  protected_contact_frames=0;single_contact_frames=0
  for t in range(horizon):
   for key,val in obs.items():arrays.setdefault(key,[]).append(val.detach().cpu().clone())
   for key in ('roi_bbox_0_gripper','roi_bbox_0_object'):
    if key not in obs:arrays.setdefault(key,[]).append(info[key].detach().cpu().clone())
   privs.append(private(info).detach().cpu());mask=masks_from_infos(info,0);assert mask is not None;masks.append(mask.detach().cpu())
   phase_rows.append(phase_state(u,info).cpu());a,lp,v,astd=sample(obs,info);behavior_means.append(mu[0].detach().cpu().clone());behavior_stds.append(astd.cpu());obs,r,_,_,info=step(a,'train')

   protected_contact_frames+=int(((info['left_object_contact_force']>=.01)|(info['right_object_contact_force']>=.01)).sum())
   single_contact_frames+=int(((info['left_object_contact_force']>=.01)^(info['right_object_contact_force']>=.01)).sum())
   distance=info['finger_center_distance'];distance_sum+=float(distance.sum());minimum_distance=min(minimum_distance,float(distance.min()));near_frames+=int((distance<.015).sum());table_frames+=int(info['touching_table'].sum());closed_sum+=float(info['gripper_close_fraction'].sum());speed_sum+=float(info['home_speed'].sum());raw_speed_sum+=float(info['home_speed_raw'].sum())
   assert bool(torch.isfinite(r).all());actions.append(a.cpu());logps.append(lp.cpu());values.append(v.cpu());rewards.append(r.cpu())
   held_frames+=int(info['home_valid_hold'].sum());grasp_frames+=int(info['grasp_bilateral_contact'].sum());lift_frames+=int(info['lifted_4cm'].sum());strict_frames+=int(info['home_stable'].sum());reward_sum+=float(r.sum())
  agent.set_critic_phase(phase_state(u,info))
  with torch.no_grad():last=agent.get_value(obs,private(info)).flatten().cpu()
  rs=torch.stack(rewards);vs=torch.stack(values);adv,returns=gae(torch,rs,vs,last)
  assert all(torch.isfinite(x).all() for x in [rs,vs,adv,returns])
  batch={key:torch.cat(v) for key,v in arrays.items()};aa=torch.cat(actions);ll=torch.cat(logps);pp=torch.cat(privs);mm=torch.cat(masks)
  adv=adv.flatten();returns=returns.flatten();indices=np.arange(batch_size);np.random.shuffle(indices)
  phase_batch=torch.cat(phase_rows);assert int(phase_batch[:,0].sum())==grasp_frames-int(info['grasp_bilateral_contact'].sum())+initial_pair_count
  retry_lanes,retry_batch=classify_rollout(attempt_observation_frames)
  assert retry_batch.shape==(batch_size,)
  summarized=summarize_attempts(retry_lanes)
  jaw_history=torch.stack(attempt_observation_frames)[:,:,-2:]
  open_seen=(jaw_history[:,closed_ids].amax(-1)<.68).any(0)
  natural=[lane for ix,lane in enumerate(retry_lanes) if ix not in closed_ids]
  # A closed reset is never credited as a failed attempt in this metric.
  natural_retry=summarize_attempts(natural)
  closed_stats=dict(episodes=len(closed_ids),opened=int(open_seen.sum()),grasp=sum(retry_lanes[ix]['ever_grasp'] for ix in closed_ids))
  assert summarized['ever_lift']==int(info['lift_ever'].sum())
  behavior_mean=torch.cat(behavior_means);behavior_std=torch.cat(behavior_stds);assert behavior_std.shape==(batch_size,8)
  policy_adv=policy_advantage(adv,phase_batch[:,5]>.5);assert torch.isfinite(policy_adv).all()
  probe_ix=indices[:640].copy();probe={key:v[probe_ix].to(dev) for key,v in batch.items()};probe_private=pp[probe_ix].to(dev);old_mu=behavior_mean[probe_ix].to(dev);old_std=behavior_std[probe_ix].to(dev)
  current_guard=None
  def measure():
   with torch.no_grad():
    agent.get_action(probe,probe_private,True,alpha=1.)
    result=float(analytic_kl(old_mu,old_std,mu[0],agent.current_action_std).mean())
    if current_guard is not None:
     go,gp,gm,gs=current_guard;agent.get_action(go,gp,True,alpha=1.)
     result=max(result,float(analytic_kl(gm,gs,mu[0],agent.current_action_std).mean()))
    return result
  initial_kl=measure();assert initial_kl<1e-4,('pre-update KL',initial_kl)
  before_main=budget.read()['main_completed'];before_roi=budget.read()['roi_completed'];before_critic=budget.read()['critic_completed']
  roi_steps=[];main_steps=[];value_steps=[];last_kl=initial_kl;grad_norms=[];agent.train()
  # Supervised perception is a separate candidate update with a smaller budget.
  for p in roi_params:p.requires_grad_(True)
  for k in range(4):
   ix=indices[k*640:(k+1)*640];mb={key:v[ix].to(dev) for key,v in batch.items()}
   gt=_stack_roi_bboxes_from_obs(mb,('gripper','object'),cam_idx=0)
   roi_net(mb['rgb_0'].float().permute(0,3,1,2)/255.)
   pred=roi_net.last_pred_bboxes_float;area=(gt[...,2]-gt[...,0]).clamp_min(0)*(gt[...,3]-gt[...,1]).clamp_min(0);visible=(area>9).float()
   box=_giou_loss(pred,gt.float(),reduction='none')*visible;rl=(box.sum(1)/visible.sum(1).clamp_min(1)).mean()+F.binary_cross_entropy(roi_net.last_vis,visible)
   assert torch.isfinite(rl);roi_optimizer.zero_grad();rl.backward();norm=torch.nn.utils.clip_grad_norm_(roi_params,.5);assert torch.isfinite(norm)
   budget.before_update('roi');proof=checked_step(roi_optimizer,roi_params,measure,.01);roi_steps.append(proof)
   if proof['accepted']:budget.after_update('roi')
   else:break
  for p in roi_params:p.requires_grad_(False)
  frozen_roi=[p.detach().clone() for p in roi_params]
  for epoch in range(c['update_epochs']):
   np.random.shuffle(indices)
   for ix0 in range(0,batch_size,c['minibatch_size']):
    ix=indices[ix0:ix0+c['minibatch_size']];mb={key:v[ix].to(dev) for key,v in batch.items()};mav=adv[ix].to(dev);mav=(mav-mav.mean())/(mav.std()+1e-8)
    pgadv=policy_adv[ix].to(dev);preheld_mb=phase_batch[ix,5].to(dev)>.5;value_weights=minibatch_weights(preheld_mb,pgadv.dtype)
    pgweights=value_weights
    agent.set_critic_phase(phase_batch[ix].to(dev))
    _,nl,entropy,nv,tcl,_=agent.get_action_and_value(mb,aa[ix].to(dev),private_obs=pp[ix].to(dev),alpha=1.,adv=mav)
    logratio=nl-ll[ix].to(dev);ratio=logratio.exp();kl=((ratio-1)-logratio).mean();last_kl=float(kl.detach())
    current_guard=(mb,pp[ix].to(dev),behavior_mean[ix].to(dev),behavior_std[ix].to(dev))
    before_per_sample=clipped_losses(ratio,pgadv);pg=(before_per_sample*pgweights).sum();before_per_sample=before_per_sample.detach().clone();vl=.5*(nv.flatten()-returns[ix].to(dev)).square().mean()
    logits=agent.last_attn_logits['rgb_0'];target=downsample_mask(mm[ix].to(dev),*logits.shape[-2:]);p=target.mean()
    lm=F.binary_cross_entropy_with_logits(logits,target,pos_weight=(1-p+1e-6)/(p+1e-6))
    loss=pg+tcl+lm;assert torch.isfinite(loss)
    optimizer.zero_grad();priority=assign_task_priority(main_named,pg,tcl+lm)
    norm=torch.nn.utils.clip_grad_norm_(actor_backbone,.5);critic_norm=torch.tensor(0.,device=dev);private_norm=torch.nn.utils.clip_grad_norm_(private_aux_params,.5)
    assert torch.isfinite(private_norm)
    baseline_task_loss=float(pg.detach())
    def task_validator():
     with torch.no_grad():
      agent.get_action(mb,pp[ix].to(dev),True,alpha=1.)
      latent=agent.inverse(aa[ix].to(dev));dist=torch.distributions.Normal(mu[0],agent.current_action_std)
      newlp=dist.log_prob(latent).sum(-1)-agent.log_jacobian(latent);rr=(newlp-ll[ix].to(dev)).exp()
      result=validate_surrogate(clipped_losses(rr,pgadv),before_per_sample,preheld_mb,pgweights);assert abs(result['task_loss_before']-baseline_task_loss)<1e-6
      return result
    assert torch.isfinite(norm) and torch.isfinite(critic_norm)
    budget.before_update('main');proof=checked_step(optimizer,main_params,measure,.05,enforce=enforce_policy_bounds,proposal_validator=task_validator);proof['gradient_priority']=priority;main_steps.append(proof)
    if proof['accepted']:budget.after_update('main')
    grad_norms.append(float(norm))
    # Critic uses disjoint parameters and its own actual-MSE transaction,
    # including when the actor proposal is rejected by KL or PPO validation.
    agent.set_critic_phase(phase_batch[ix].to(dev));critic_optimizer.zero_grad()
    value_target=returns[ix].to(dev)
    def value_errors():return (agent.get_value(mb,pp[ix].to(dev)).flatten()-value_target).square()
    value_loss=.25*(value_errors()*value_weights).sum();assert torch.isfinite(value_loss);value_loss.backward()
    value_grad_norm=torch.nn.utils.clip_grad_norm_(critic_params,.5);assert torch.isfinite(value_grad_norm)
    budget.before_update('critic');value_proof=checked_value_step(critic_optimizer,critic_params,value_errors,value_weights,preheld_mb);value_steps.append(value_proof)
    if value_proof['accepted']:budget.after_update('critic')
  current_guard=None
  assert all(torch.equal(p,v) for p,v in zip(roi_params,frozen_roi)),'ROI changed during PPO'
  assert measure()<=.05+1e-6,'accepted policy exceeded probe KL bound'

  budget.flush()
  health=dict(iteration=iteration,training_completed=budget.read()['training_completed'],budget=budget.read(),
      actor_updates=sum(int(x['accepted']) for x in main_steps),roi_updates=sum(int(x['accepted']) for x in roi_steps),
      critic_updates=sum(int(x['accepted']) for x in value_steps),post_KL=measure(),training_metrics=summarized,natural_start_metrics=natural_retry,closed_start_metrics=closed_stats,
      mean_reward=reward_sum/batch_size,seconds=time.monotonic()-iteration_start)
  with (W/'health.jsonl').open('a') as f:f.write(json.dumps(health)+'\n')
  save('HEALTH.json',health)
  print('PPO',iteration,health['training_completed'],health['actor_updates'],health['roi_updates'],flush=True)
  if iteration in c['eval_rounds']:
   stats=evaluate(iteration)
   rank=(stats['ever_grasp'],stats['ever_lift'],stats['stable_lift_after_retry'],stats['hold_end'])
   if rank>best:
    best=rank;checkpoint(iteration,'best.pt');save('BEST.json',dict(iteration=iteration,rank=rank))
  if iteration==1 or iteration%16==0 or iteration in c['eval_rounds']:checkpoint(iteration,'latest.pt')
 assert budget.read()['training_completed']==50000000 and not loads
 save('RESULT.json',dict(budget=budget.read(),best=best,from_scratch=True));env.close()
if __name__=='__main__':
 try:main()
 except BaseException:
  save('FAILURE.json',dict(traceback=traceback.format_exc()));raise
