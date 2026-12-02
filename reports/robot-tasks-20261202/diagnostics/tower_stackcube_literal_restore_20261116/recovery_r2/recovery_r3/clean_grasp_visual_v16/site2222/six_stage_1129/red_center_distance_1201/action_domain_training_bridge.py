"""Fresh same Stack reward/backbone/PPO, declared Gaussian parameter constraints."""
import json,pathlib,hashlib,time,random,os
import torch,numpy as np
import full_training_bridge as original
from fresh_budget import Budget,BATCH,END,TRAIN_CONTROLS,CAP
from action_domain import stable_agent_class,MEAN_PROTOCOL,STD_PROTOCOL,GRIPPER_STD_FLOOR
from actor_box_routes import with_actor_boxes
from actor_phase_routes import with_actor_phase
from actor_release_roles import with_release_roles
PROTOCOL='Tower_recorded_release_roles_v1'
REWARD='tower_six_stage_red_center_distance_v5'
class Context(original.Context):
 def __init__(self,spec,emit,save):
  self.spec=spec;self.emit=emit;self.save=save;self.budget=Budget(emit);self.module=None;self.envs={};self.vectors={};self.iteration=0;self.history=[];self.last_CP=None;self.initialized=False;self.started=time.monotonic();self.checkpoint=None;self.outer_end=END;self.measurement=False;self._home=False;self._first_input=False;self._agent=None
  if spec['outer_iteration_limit']!=2441 or spec['policy_protocol']!=PROTOCOL:raise ValueError('explicit fresh phase-handoff recipe')
 def initialize(self,agent,optimizer,args):
  if self.initialized or args.checkpoint is not None or optimizer.state_dict()['state']:raise ValueError('fresh empty Adam only')
  p=pathlib.Path(self.spec['checkpoint']);raw=p.read_bytes()
  if hashlib.sha256(raw).hexdigest()!=self.spec['checkpoint_sha256']:raise ValueError('initializer SHA')
  cp=torch.load(p,map_location='cpu',weights_only=False)
  if cp['schema']!='tower_phase_handoff_fresh_cpu_v1'or cp['model_step']!=0 or cp['optimizer_steps']!=0 or cp['parent_checkpoint']is not None or cp['optimizer']['state']or cp['source_sha256']!=original.SOURCE_SHA:raise ValueError('genuine fresh0 required')
  if cp['policy_protocol']!='Tower_phase_handoff_named_boxes_v1' or cp['architecture']['actor_first_linear_input']!=512 or cp['architecture']['mean_protocol']!=MEAN_PROTOCOL or cp['architecture']['std_protocol']!=STD_PROTOCOL:raise ValueError('distribution declaration')
  if agent.actor_mean[0].in_features!=512 or tuple(agent.feature_net._dual_roi_keys)!=('gripper','cube_a','cube_b','cube_c')or not agent.uses_named_camera_boxes or not agent.uses_phase_handoff or not agent.uses_release_history:raise ValueError('named box and phase routes required')
  if optimizer.state_dict()['param_groups']!=cp['optimizer']['param_groups']:raise ValueError('original Adam groups')
  agent.load_state_dict(cp['agent'],strict=True);optimizer.load_state_dict(cp['optimizer'])
  if original.tensor_digest(agent.state_dict())!=cp['model_digest']or optimizer.state_dict()['state']:raise ValueError('fresh initializer mismatch')
  if len(agent.state_dict())!=66 or agent.actor_logstd.shape!=(1,8)or float(agent.actor_logstd.exp()[0,-1])<GRIPPER_STD_FLOOR:raise ValueError('distribution parameter state')
  if float(os.environ.get('STACK_BOUND_C','0'))!=0 or int(os.environ.get('STACK_CRITIC_WARM','0'))!=0 or os.environ.get('STACK_LOGSTD_G')or os.environ.get('STACK_RESUME'):raise ValueError('no hidden overrides')
  torch.set_rng_state(cp['rng']['torch_cpu']);torch.cuda.manual_seed(1);self.initialized=True;self._agent=agent
  self.emit('INITIALIZATION.json',dict(model_step=0,optimizer_steps=0,optimizer_states=0,parent_checkpoint=None,random_seed=1,fresh_CPU_model_sha256=cp['model_digest'],fresh_file_sha256=self.spec['checkpoint_sha256'],policy_protocol=PROTOCOL,old_policy_loaded=False,old_Adam_loaded=False,old_RNG_loaded=False,actor_first_linear_input=512,mean_protocol=MEAN_PROTOCOL,std_protocol=STD_PROTOCOL,gripper_std_floor=GRIPPER_STD_FLOOR,named_camera_box_features=20,phase_handoff_actor_input=1,scope='Fresh seed-one tensors and empty Adam; release history selects camera roles for the actor.'))
  return 1
 def begin(self,it,args,agent,optimizer):
  super().begin(it,args,agent,optimizer)
  if args.partial_reset or args.reconfiguration_freq!=5 or args.eval_reconfiguration_freq!=1:raise ValueError('original reset semantics')
  if not self._home:
   u=self.envs['train']().unwrapped;q=u.agent.robot.get_qpos();target=u.agent.controller.controllers['arm']._target_qpos;err=float((q[:,:7]-target).abs().max())
   if not torch.isfinite(q).all()or err>.01:raise RuntimeError('HOME tracking before first policy action')
   self.emit('TRAIN_START_HOME.json',dict(iteration=it,max_actual_target_error=err,actual_arm_qpos=q[0,:7].cpu().tolist(),target=target[0].cpu().tolist(),policy_actions=0,parent_checkpoint=None,nominal_HOME_plus_original_joint_noise_rad=.02))
   from native_reference_gate import validate
   self.emit('NATIVE_REWARD_GATE.json',validate(u))
   self.emit('POLICY_ACTION_DOMAIN_NATIVE_BINDING.json',dict(passed=True,policy_protocol=PROTOCOL,mean_protocol=MEAN_PROTOCOL,std_protocol=STD_PROTOCOL,gripper_std_floor=GRIPPER_STD_FLOOR,actor_first_linear_input=512,actor_robot_state22=True,observed_state_width=23,recorded_release_ticks=10,ROIs=list(agent.feature_net._dual_roi_keys),named_camera_box_features=20,phase_handoff_actor_input=1,source_sha256=original.SOURCE_SHA,Normal_sampling_and_density_bodies_inherited=True,no_sampling_transform_or_Jacobian=True,controller_unchanged=True,before_first_policy_control=True))
   self._home=True
 def observe(self,phase,u,action,info):
  mean=self._agent._action_domain_last_mean;std=self._agent.actor_logstd.detach().exp()
  if mean.shape!=action.shape or not torch.isfinite(mean).all()or bool((mean.abs()>1).any())or not torch.isfinite(std).all()or float(std[0,-1])<GRIPPER_STD_FLOOR-1e-7:raise ValueError('actual effective Normal parameters violated declared bounds')
  if phase=='train'and not self._first_input:
   if action.shape!=(128,8)or not torch.isfinite(action).all():raise ValueError('actual first128 raw Normal samples')
   self.emit('FIRST_ACTUAL_POLICY_BATCH.json',dict(passed=True,policy_protocol=PROTOCOL,actual_batch=128,actual_input_keys=['state','rgb_0'],actor_first_linear_input=512,named_camera_box_features=20,phase_handoff_actor_input=1,effective_all8_mean_min=float(mean.min()),effective_all8_mean_max=float(mean.max()),effective_gripper_std=float(std[0,-1]),raw_Normal_samples_finite=True,raw_sample_not_tanh_transformed=True,existing_policy_calls_only=True,new_controls=0,new_Adam=0));self._first_input=True
 def optimizer_before(self,agent,optimizer,logratio,loss):
  first=self.budget.opt_attempt==0;super().optimizer_before(agent,optimizer,logratio,loss)
  if first:self.emit('FIRST_ONPOLICY_RECOMPUTATION.json',dict(passed=True,actual_original_first_minibatch=logratio.numel(),max_abs_logprob_difference=float(logratio.detach().abs().max()),before_first_optimizer_update=True,policy_protocol=PROTOCOL,original_threshold=1e-4,actual_Gaussian_parameters_shared_by_sampling_and_recomputation=True))
 def full_checkpoint(self,agent,optimizer,it,label):
  state=dict(schema='tower_release_roles_fresh_v1',agent=agent.state_dict(),optimizer=optimizer.state_dict(),next_iteration=int(it)+1,model_step=int(it)*BATCH,optimizer_steps=self.budget.opt_return,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate(),budget=self.budget.snapshot(),source_sha256=original.SOURCE_SHA,initial_checkpoint_sha256=self.spec['checkpoint_sha256'],architecture=dict(actor_state=23,original_robot_measurements=22,recorded_release_ticks=10,private=30,roi=4,actor_first_linear_input=512,image_geometry=20,named_camera_box_features=20,phase_handoff_actor_input=1,mean_protocol=MEAN_PROTOCOL,std_protocol=STD_PROTOCOL,gripper_std_floor=GRIPPER_STD_FLOOR),eval_history=list(self.history),parent_checkpoint=None,policy_protocol=PROTOCOL,reward_version=REWARD,initialization='fresh_seed1_empty_Adam_release_roles_v1',original_charged_total=self.budget.charged_training,original_alpha_scale_steps=10000000)
  self.last_CP=self.save(label,state);return self.last_CP
 def evaluate(self,agent,it):
  result=super().evaluate(agent,it);result.update(policy_protocol=PROTOCOL,reward_version=REWARD,mean_protocol=MEAN_PROTOCOL,std_protocol=STD_PROTOCOL);self.emit('evaluation_%04d.json'%it,result);return result
 def checkpoint_hook(self,agent,optimizer,it,args):
  if it==3:
   cp=self.full_checkpoint(agent,optimizer,it,'watch_0003.pt');self.emit('WATCH_READY.json',dict(iteration=it,model_step=it*BATCH,checkpoint=cp))
  super().checkpoint_hook(agent,optimizer,it,args)
 def finish(self):
  b=self.budget;expected=sorted(set(list(range(82,END+1,82))+[END]))
  if b.returned['train']['lane_controls']!=TRAIN_CONTROLS or b.charged_training!=CAP or b.opt_attempt!=b.opt_return:raise RuntimeError('incomplete selected quantity')
  if [x['iteration']for x in self.history]!=expected or any(x['episodes']!=256 for x in self.history):raise RuntimeError('formal256 history incomplete')
  root=pathlib.Path(self.spec['workdir'])/'artifacts/native';manifest=[]
  for e in self.history:
   p=root/('evaluation_%04d.json'%e['iteration'])
   if json.loads(p.read_bytes())!=e:raise RuntimeError('saved formal mismatch')
   manifest.append(dict(iteration=e['iteration'],episodes=256,success=e['success'],training_model_step=e['training_model_step'],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
  result=dict(passed=True,model_step=END*BATCH,original_charged_total=CAP,optimizer_steps=b.opt_return,parent_checkpoint=None,eval_history_compact=manifest,complete_eval_history_in_checkpoint=True,checkpoint=self.last_CP,budget=b.snapshot(),policy_protocol=PROTOCOL,reward_version=REWARD,named_camera_box_features=20,phase_handoff_actor_input=1,qualified_expert=False,task_success_not_implied=True)
  if len(json.dumps(result,allow_nan=False).encode())>65536:raise RuntimeError('compact final record bound')
  self.emit('TRAINING_RESULT.json',result);return result
def load_training_module(context):
 m=original.load_training_module(context);raw=m.Agent;stable=stable_agent_class(raw)
 if stable.get_action is not raw.get_action or stable.get_action_and_value is not raw.get_action_and_value:raise ValueError('original Normal method bodies changed')
 m.Agent=with_release_roles(with_actor_phase(with_actor_boxes(stable)))
 return m
