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
   for mode in ['control','slow']:
    random.seed(1922001);np.random.seed(1922001);torch.manual_seed(1922001);torch.cuda.manual_seed_all(1922001)
    obs,info=eval_envs.reset(seed=223011)
    for k,val in dict(q=u.agent.robot.get_qpos(),pen=u.pen.pose.raw_pose,holder=u.holder.pose.raw_pose,state=obs['state'],rgb=obs['rgb_0']).items():
     assert np.array_equal(arr(val),ref['original_initial_'+k]),k
    trigger=[-1,-1];streak=[0,0];locked=[None,None];initial=[0.,0.];previous=[0.,0.]
    trace=[];frames=[];applied=[]
    for t in range(300):
     axis,_=u._pen_long_axis_world()
     dist=effective_distance(u.agent.tcp_pos-info['grasp_target'],axis,.0025)
     ready=(dist<=.005)&(info['approach_down_score']>=.95)&(info['tcp_jaw_to_pen_perp_score']>=.90)
     act=actions[t].clone()
     for i in range(2):
      streak[i]=streak[i]+1 if bool(ready[i]) else 0
      if trigger[i]<0 and streak[i]>=3:
       trigger[i]=t;initial[i]=float(info['gripper_closed_fraction'][i])
      if mode=='slow' and trigger[i]>=0:
       if locked[i] is None and bool(info['is_grasped'][i]):
        locked[i]=min(previous[i],float(info['gripper_closed_fraction'][i])+.003)
       elapsed=t-trigger[i]+1;phase=min(1.,elapsed/32.)
       target=initial[i]+(.75-initial[i])*phase**2*(3-2*phase)+min(.14,max(0,elapsed-32)*.0025)
       previous[i]=target if locked[i] is None else locked[i]
       act[i,-1]=2*previous[i]-1
     assert torch.equal(act[:,:7],actions[t,:,:7]) and torch.equal(act[2:],actions[t,2:])
     forces=torch.stack([u.scene.get_pairwise_contact_forces(l,u.pen).norm(dim=-1) for l in u.agent.robot.links]).amax(0)
     table=torch.stack([u.scene.get_pairwise_contact_forces(l,u.table_scene.table).norm(dim=-1) for l in (u.agent.finger1_link,u.agent.finger2_link)]).amax(0)
     vals=dict(pen_pose=u.pen.pose.raw_pose,tcp=u.agent.tcp_pos,robot_pen_force=forces,finger_table_force=table,pen_lower_tip_z=info['pen_lower_tip'][:,2],distance=dist,ready=ready)
     for k in ('gripper_closed_fraction','is_grasped','pen_center_z','grasp_target_dist','approach_down_score','tcp_jaw_to_pen_perp_score','self_coll','arm_touching_table','success','pen_touching_table','left_pen_force','right_pen_force'):vals[k]=info[k]
     trace.append({k:arr(val[:2]) for k,val in vals.items()})
     if t%2==0:frames.append(arr(obs['rgb_0'][:2]))
     if t<299:
      applied.append(arr(act[:2]))
      obs,_,term,trunc,info=eval_envs.step(act)
      assert not term.any() and not trunc.any()
    data={k:np.stack([r[k] for r in trace]) for k in trace[0]}
    data.update(trigger=trigger,action=np.stack(applied),video=np.stack(frames))
    path=self.dir/(mode+'.npz');np.savez_compressed(path,**data)
    manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    self.write('SHARDS.json',manifest)
   self.write('COMPLETED.json',dict(shards=manifest,zero_updates=not bool(optimizer.state)))
   os._exit(0)
