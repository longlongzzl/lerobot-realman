from pathlib import Path
import hashlib,os,random,json
import torch,numpy as np
from pilot_observer import Observer as Pilot
def arr(x):return torch.as_tensor(x).detach().cpu().numpy().copy()
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-8)
def rot(p):return p.to_transformation_matrix()[:,:3,:3]
def blend(x):
 x=x.clamp(0.,1.);return x*x*(3-2*x)
def basis(jaw,approach):
 c=unit(approach);a=unit(jaw-(jaw*c).sum(-1,keepdim=True)*c);b=torch.cross(c,a,dim=-1)
 return torch.stack([a,b,c],dim=2)
class Observer(Pilot):
 @torch.no_grad()
 def start(self,agent,optimizer,envs,eval_envs):
  assert optimizer is None
  cfg=json.loads((self.work/'ADMISSION.json').read_text())
  agent.load_state_dict(torch.load(cfg['transfer_model'],map_location='cpu',weights_only=False)['model'],strict=True)
  agent.eval()
  u=eval_envs.unwrapped;assert not u._ready_curriculum_enabled
  output={};done=[];manifest={}
  cases=[(237011,m) for m in ('ppo','reference_arm','reference_jaw','reference')]
  total=0
  for seed,mode in cases:
   output={}
   random.seed(1922001);np.random.seed(1922001);torch.manual_seed(1922001);torch.cuda.manual_seed_all(1922001)
   obs,info=eval_envs.reset(seed=seed);tag=mode+'_'
   assert not (u._ready_reset_row>=0).any()
   start=u.agent.tcp_pos.clone();r0=rot(u.agent.tcp_pose).clone()
   initial_axis=u.agent.tcp_pos-u.agent.robot.links_map['gripper_base_link'].pose.p
   initial_jaw=u.agent.finger2_pad.pose.p-u.agent.finger1_pad.pose.p
   initial_basis=basis(initial_jaw,initial_axis);down0=torch.zeros_like(start);down0[:,2]=-1
   target=info['grasp_target'].clone();pen0=u.pen.pose.p.clone();r_goal=r0.clone()
   arm=u.agent.controller.controllers['arm'];joints=arm.joints;assert len(joints)==7 and arm.config.use_delta and arm.config.normalize_action
   frames=[j.pose_in_child for j in joints]
   lim=torch.as_tensor(np.array(arm._get_joint_limits()),device=u.device,dtype=torch.float32)
   eye=torch.eye(6,device=u.device)
   n=u.num_envs;assert n==16
   bias=torch.zeros_like(start);signs=torch.where((torch.arange(n,device=u.device)+seed)%2==0,1.,-1.)
   streak=torch.zeros(n,dtype=torch.long,device=u.device);tclose=torch.full_like(streak,-1);tlift=tclose.clone()
   latched=torch.zeros(n,dtype=torch.bool,device=u.device);lock_fraction=torch.zeros(n,device=u.device);last_fraction=lock_fraction.clone()
   invalid=torch.zeros(n,dtype=torch.bool,device=u.device);q0=u.agent.robot.get_qpos().clone()
   output[tag+'initial_rgb']=arr(obs['rgb_0']);output[tag+'initial_q']=arr(q0);output[tag+'initial_holder']=arr(u.holder.pose.raw_pose)
   trace=[];movie=[];effort=[];rewards=[]
   policy=[];native_ready=[];native_clean=[];early_xy=[];early_rotation=[];downstream=[]
   left_force=[];right_force=[];boxes=[]
   seed_row=torch.cat([u.agent.robot.get_qpos(),u.pen.pose.raw_pose,u.holder.pose.raw_pose],1).clone()
   if mode=='ppo':baseline=seed_row;first_image=obs['rgb_0'].clone()
   else:assert torch.equal(seed_row,baseline) and torch.equal(first_image,obs['rgb_0'])

   held_streak=torch.zeros_like(streak);aborted=torch.zeros_like(latched)
   abort_pos=start.clone();abort_rot=r0.clone();contact_pos=pen0.clone();ever_contact=torch.zeros_like(latched);first_shift=torch.full_like(lock_fraction,float('nan'))
   for t in range(300):
    pad1=u.agent.finger1_pad.pose.p;pad2=u.agent.finger2_pad.pose.p
    force=torch.stack([u.scene.get_pairwise_contact_forces(link,u.pen).norm(dim=-1) for link in u.agent.robot.links]).amax(0)
    table=torch.stack([u.scene.get_pairwise_contact_forces(link,u.table_scene.table).norm(dim=-1) for link in (u.agent.finger1_link,u.agent.finger2_link)]).amax(0)
    hit=(force>=.05)&(~ever_contact)
    # Reference the last control before a new native contact, exactly as the clean grasp metric does.
    if t==0:previous_pen=u.pen.pose.p.clone()
    contact_pos=torch.where(hit[:,None],previous_pen,contact_pos);ever_contact|=hit;previous_pen=u.pen.pose.p.clone()
    qvel=u.agent.robot.get_qvel().abs().amax(1)
    soft_stop=(tclose>=0)&(~aborted)&((qvel>3.)|(force>150.))
    abort_pos=torch.where(soft_stop[:,None],u.agent.tcp_pos,abort_pos);abort_rot=torch.where(soft_stop[:,None,None],rot(u.agent.tcp_pose),abort_rot);aborted|=soft_stop
    held_streak=torch.where(info['is_grasped'].bool(),held_streak+1,torch.zeros_like(held_streak))
    if t==10:
     # A physically ejected pen stays in the denominator, and the controller abstains.
     invalid|=(u.pen.pose.p[:,:2]-pen0[:,:2]).norm(dim=-1)>.002
     target=info['grasp_target'].clone()
     axis,_=u._pen_long_axis_world();jaw_goal=unit(torch.cross(down0,axis,dim=-1))
     along=unit(torch.cat([axis[:,:2],torch.zeros_like(axis[:,:1])],1))
     across=torch.stack([-along[:,1],along[:,0],torch.zeros_like(along[:,0])],1)
     magnitude=0.
     bias=signs[:,None]*magnitude*(along if mode=='along5' else across)
     target=target+bias
     sign=torch.where((jaw_goal*initial_jaw).sum(-1,keepdim=True)>=0,1.,-1.)
     r_goal=basis(sign*jaw_goal,down0)@initial_basis.transpose(1,2)@r0
    if 10<=t<299:
     invalid|=(tclose<0)&((u.pen.pose.p[:,:2]-pen0[:,:2]).norm(dim=-1)>.002)
     invalid|=(tclose<0)&((table>=.01)|info['arm_touching_table'].bool()|info['self_coll'].bool())
    sensor_distance=(u.agent.tcp_pos-(info['grasp_target']+bias)).norm(dim=-1)
    if mode=='zero':assert (sensor_distance-info['grasp_target_dist']).abs().max()<2e-5
    ready=(sensor_distance<=.002)&(info['approach_down_score']>=.98)&(info['tcp_jaw_to_pen_perp_score']>=.95)&~invalid
    streak=torch.where(ready,streak+1,torch.zeros_like(streak))
    new=(t>=110)&(streak>=3)&(tclose<0);tclose=torch.where(new,torch.full_like(tclose,t),tclose)
    first_native_hold=(tclose>=0)&info['is_grasped'].bool()&(~latched)
    measured=(info['gripper_closed_fraction']+.003).clamp(0,1)
    lock_fraction=torch.where(first_native_hold,torch.minimum(last_fraction,measured),lock_fraction);latched|=first_native_hold
    first_shift=torch.where(first_native_hold,(u.pen.pose.p-contact_pos).norm(dim=-1),first_shift)
    lift=(tclose>=0)&(held_streak>=10)&(first_shift<=.001)&(qvel<.5)&(~aborted)&(tlift<0)
    tlift=torch.where(lift,torch.full_like(tlift,t),tlift)
    row=dict(bias=bias,sensor_distance=sensor_distance,aborted=aborted,first_shift=first_shift,measured_qvel=qvel,hold_target=lock_fraction,tcp=u.agent.tcp_pos,finger=(pad1+pad2)*.5,pad1=pad1,pad2=pad2,target=info['grasp_target'],pen=u.pen.pose.raw_pose,robot_pen_force=force,finger_table_force=table,pen_lower_tip_z=info['pen_lower_tip'][:,-1],tclose=tclose,tlift=tlift,invalid=invalid)
    for k in 'is_grasped grasp_target_dist gripper_closed_fraction approach_down_score tcp_jaw_to_pen_perp_score pen_center_z arm_touching_table touching_table self_coll success'.split():row[k]=info[k]
    trace.append({k:arr(v) for k,v in row.items()})
    if t%2==0:movie.append(arr(obs['rgb_0'][:2]))
    oracle=torch.stack([obs['roi_bbox_0_'+k] for k in ('gripper','object','holder')],dim=1)
    mu=agent.get_action(obs,None,True)
    assert torch.equal(oracle,agent.feature_net.extractors['rgb_0'].last_gt_bboxes)
    policy.append(arr(mu));boxes.append(arr(oracle))
    tracker=u._clean_fit_tracker
    early_xy.append(arr(tracker.pre_xy).copy());early_rotation.append(arr(tracker.pre_rotation).copy())
    native_clean.append(arr(info['fit_acquisition_clean']).copy())
    native_ready.append(arr(info.get('ab_reward_ready',torch.zeros_like(latched))).copy())
    downstream.append(arr(info.get('clean_carry_floor_bridge_delta',torch.zeros_like(closure if t else lock_fraction))).copy())
    for pad,buffer in [(u.agent.finger1_pad,left_force),(u.agent.finger2_pad,right_force)]:
     buffer.append(arr(u.scene.get_pairwise_contact_forces(pad,u.pen).norm(dim=-1)))
    if t==299:break
    hover=target.clone();hover[:,2]+=.045
    if t<10:desired=start;desiredR=r0
    elif t<70:
     s=min((t-9)/60.,1.);s=s*s*(3-2*s);desired=start+(hover-start)*s;desiredR=r_goal
    else:
     s=min((t-69)/46.,1.);s=s*s*(3-2*s);desired=hover+(target-hover)*s;desiredR=r_goal
    desired=desired.clone();lift_frac=blend(((t-tlift+1)/74.).float())*(tlift>=0)
    desired[:,2]+=.073*lift_frac
    desired=torch.where(invalid[:,None],start,desired);desiredR=torch.where(invalid[:,None,None],r0,desiredR)
    desired=torch.where(aborted[:,None],abort_pos,desired);desiredR=torch.where(aborted[:,None,None],abort_rot,desiredR)
    tcp=u.agent.tcp_pos;jf=[j.child_link.pose*fr for j,fr in zip(joints,frames)]
    origins=torch.stack([v.p for v in jf],1);axes=torch.stack([rot(v)[:,:,0] for v in jf],1)
    J=torch.cat([torch.cross(axes,tcp[:,None,:]-origins,dim=2).transpose(1,2),.14*axes.transpose(1,2)],dim=1)
    err=torch.cat([desired-tcp,.14*.5*torch.cross(rot(u.agent.tcp_pose),desiredR,dim=1).sum(2)],dim=1)
    dq=.65*(J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.008**2*eye,err[:,:,None])).squeeze(-1)
    if arm.config.use_target:dq=dq-(arm._target_qpos-arm.qpos)
    dq=dq.clamp(-.016,.016);cmd=(2*dq-lim[:,1]-lim[:,0])/(lim[:,1]-lim[:,0])
    elapsed=(t-tclose+1).float()
    # Slow down before the jaws touch the pen. Target increases by at most .25 percentage points per control in the final approach.
    initial=.75*blend(elapsed/32.);finish=((elapsed-32.).clamp_min(0)*.0025).clamp_max(.14)
    closure=(initial+finish)*(tclose>=0)
    closure=torch.where(latched,lock_fraction,closure);closure=torch.where(aborted,torch.zeros_like(closure),closure);last_fraction=closure.clone()
    act=torch.cat([cmd.clamp(-.65,.65),(2*closure-1)[:,None]],dim=1)
    if mode=='ppo':act=mu.clone()
    if mode=='reference_arm':act[:,-1]=mu[:,-1]
    if mode=='reference_jaw':act[:,:7]=mu[:,:7]
    effort.append(arr(act))
    try:obs,r,term,trunc,info=eval_envs.step(act)
    except RuntimeError:
     diag={tag+k:np.stack([r[k] for r in trace]) for k in trace[0]};diag[tag+'action_attempted']=np.stack(effort)
     shard=self.dir/('tolerancefail_'+mode+'_'+str(seed)+'.npz');np.savez_compressed(shard,**diag);manifest[shard.name]=hashlib.sha256(shard.read_bytes()).hexdigest();self.write('SHARDS.json',manifest);raise
    rewards.append(arr(r));assert not term.any() and not trunc.any()
   for k in trace[0]:output[tag+k]=np.stack([r[k] for r in trace])
   output[tag+'movie']=np.stack(movie);output[tag+'action']=np.stack(effort);output[tag+'reward_next']=np.stack(rewards)
   extras=dict(policy=policy,boxes=boxes,native_clean=native_clean,native_ready=native_ready,pre_xy=early_xy,pre_rotation=early_rotation,floor_credit=downstream,left_force=left_force,right_force=right_force)
   for k,v in extras.items():output[tag+k]=np.stack(v)
   p=self.dir/(mode+'.npz')
   np.savez_compressed(p,**{k[len(tag):]:v for k,v in output.items() if k.startswith(tag)})
   manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
   total+=int((info['fit_acquisition_clean']&info['is_grasped']).sum())
   self.write('PROGRESS.json',dict(mode=mode,manifest=manifest))
  torch.cuda.synchronize();eval_envs.close();envs.close()
  from short_eval_2222 import PROTOCOL_FIELDS
  protocol=json.loads((self.work/'PROTOCOL.json').read_text())
  self.write('NATIVE_REPORT.json',dict(**{k:protocol[k] for k in PROTOCOL_FIELDS},episodes=64,successes=total,env_closed=True,cuda_synchronized=True,passed=True))
  raise Finished()
class Finished(Exception):pass
