from pathlib import Path
import hashlib,json,os,random
import numpy as np
import torch
from pilot_observer import Observer as Pilot
from segment_reward import effective_distance

def arr(t):
 return t.detach().cpu().numpy().copy()

class Observer(Pilot):
 @torch.no_grad()
 def start(self,agent,optimizer,envs,eval_envs):
  cfg=json.loads((self.work/'ADMISSION.json').read_text())
  assert not optimizer.state and cfg['training_steps_cap']==0
  u=eval_envs.unwrapped
  assert u.num_envs==16 and not u._ready_curriculum_enabled
  with np.load(cfg['recording']) as ref:
   actions=torch.as_tensor(ref['original_mean'],device=u.device)
   assert actions.shape==(300,16,8)
   manifest={}
   eye=torch.eye(6,device=u.device)
   for mode in ['replay_until_stable','hold_pose_on_grasp']:
    random.seed(1922001);np.random.seed(1922001);torch.manual_seed(1922001);torch.cuda.manual_seed_all(1922001)
    obs,info=eval_envs.reset(seed=223011)
    arm=u.agent.controller.controllers['arm']
    joints=arm.joints;joint_frames=[j.pose_in_child for j in joints]
    lim=torch.as_tensor(np.array(arm._get_joint_limits()),device=u.device,dtype=torch.float32)
    for k,val in dict(q=u.agent.robot.get_qpos(),pen=u.pen.pose.raw_pose,holder=u.holder.pose.raw_pose,state=obs['state'],rgb=obs['rgb_0']).items():
     assert np.array_equal(arr(val),ref['original_initial_'+k]),k
    trigger=[-1,-1];streak=[0,0];locked=[None,None];initial=[0.,0.];previous=[0.,0.]
    trace=[];frames=[];applied=[]
    first=[-1,-1];lift=[-1,-1];stable=[0,0];lost=[0,0];halt=[False,False]
    target_pos=u.agent.tcp_pos.clone();target_rot=u.agent.tcp_pose.to_transformation_matrix()[:,:3,:3].clone()
    height=[0.,0.]
    for t in range(430):
     axis,_=u._pen_long_axis_world()
     dist=effective_distance(u.agent.tcp_pos-info['grasp_target'],axis,.0025)
     ready=(dist<=.005)&(info['approach_down_score']>=.95)&(info['tcp_jaw_to_pen_perp_score']>=.90)
     act=actions[min(t,298)].clone()
     if t>=299:act[:,:7]=0
     servo=[False,False]
     for i in range(2):
      streak[i]=streak[i]+1 if bool(ready[i]) else 0
      if trigger[i]<0 and streak[i]>=3:
       trigger[i]=t;initial[i]=float(info['gripper_closed_fraction'][i])
      if trigger[i]>=0:
       if locked[i] is None and bool(info['is_grasped'][i]):
        locked[i]=min(previous[i],float(info['gripper_closed_fraction'][i])+.003)
        first[i]=t
        target_pos[i]=u.agent.tcp_pos[i]
        target_rot[i]=u.agent.tcp_pose.to_transformation_matrix()[i,:3,:3]
       elapsed=t-trigger[i]+1;phase=min(1.,elapsed/32.)
       target=initial[i]+(.75-initial[i])*phase**2*(3-2*phase)+min(.14,max(0,elapsed-32)*.0025)
       previous[i]=target if locked[i] is None else min(.89,locked[i]+min(.03,.0015*(t-first[i]+1)))
       act[i,-1]=2*previous[i]-1
      held=bool(info['is_grasped'][i])
      stable[i]=stable[i]+1 if held else 0
      if stable[i]>=10 and lift[i]<0:
       lift[i]=t
       target_pos[i]=u.agent.tcp_pos[i]
       target_rot[i]=u.agent.tcp_pose.to_transformation_matrix()[i,:3,:3]
      if lift[i]>=0:
       lost[i]=0 if held else lost[i]+1
       if lost[i]>=3:halt[i]=True
       if not halt[i]:
        phase=min(1.,(t-lift[i]+1)/82.)
        height[i]=.073*phase**2*(3-2*phase)
      servo[i]=lift[i]>=0 or (mode=='hold_pose_on_grasp' and first[i]>=0)
     if any(servo):
      tcp=u.agent.tcp_pos;rot=u.agent.tcp_pose.to_transformation_matrix()[:,:3,:3]
      jf=[j.child_link.pose*fr for j,fr in zip(joints,joint_frames)]
      origin=torch.stack([p.p for p in jf],1);axes=torch.stack([p.to_transformation_matrix()[:,:3,0] for p in jf],1)
      J=torch.cat([torch.cross(axes,tcp[:,None,:]-origin,dim=2).transpose(1,2),.14*axes.transpose(1,2)],dim=1)
      des=target_pos.clone();des[:2,2]+=torch.tensor(height,device=u.device)
      err=torch.cat([des-tcp,.14*.5*torch.cross(rot,target_rot,dim=1).sum(2)],dim=1)
      dq=.65*(J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.008**2*eye,err[:,:,None])).squeeze(-1)
      if arm.config.use_target:dq=dq-(arm._target_qpos-arm.qpos)
      cmd=((2*dq.clamp(-.016,.016)-lim[:,1]-lim[:,0])/(lim[:,1]-lim[:,0])).clamp(-.65,.65)
      for i in range(2):
       if servo[i]:act[i,:7]=cmd[i]
     for i in range(2):
      if t<299 and not servo[i]:assert torch.equal(act[i,:7],actions[t,i,:7])

     forces=torch.stack([u.scene.get_pairwise_contact_forces(l,u.pen).norm(dim=-1) for l in u.agent.robot.links]).amax(0)
     table=torch.stack([u.scene.get_pairwise_contact_forces(l,u.table_scene.table).norm(dim=-1) for l in (u.agent.finger1_link,u.agent.finger2_link)]).amax(0)
     vals=dict(pen_pose=u.pen.pose.raw_pose,tcp=u.agent.tcp_pos,robot_pen_force=forces,finger_table_force=table,pen_lower_tip_z=info['pen_lower_tip'][:,2],distance=dist,ready=ready)
     for k in ('gripper_closed_fraction','is_grasped','pen_center_z','grasp_target_dist','approach_down_score','tcp_jaw_to_pen_perp_score','self_coll','arm_touching_table','success','pen_touching_table','left_pen_force','right_pen_force'):vals[k]=info[k]
     trace.append({k:arr(val[:2]) for k,val in vals.items()})
     if t%2==0:frames.append(arr(obs['rgb_0'][:2]))
     if t<429:
      applied.append(arr(act[:2]))
      obs,_,term,trunc,info=eval_envs.step(act)
      assert not term.any() and not trunc.any()
    data={k:np.stack([r[k] for r in trace]) for k in trace[0]}
    data.update(trigger=trigger,first=first,lift=lift,halt=halt,action=np.stack(applied),video=np.stack(frames))
    path=self.dir/(mode+'.npz');np.savez_compressed(path,**data)
    manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    self.write('SHARDS.json',manifest)
   self.write('COMPLETED.json',dict(shards=manifest,zero_updates=not bool(optimizer.state)))
   os._exit(0)
