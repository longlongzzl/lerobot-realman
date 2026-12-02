import json,hashlib,random,os
from pathlib import Path
import torch,numpy as np
from pilot_observer import Observer as Pilot
from segment_reward import effective_distance
from reward_candidate import readiness

def arr(x):return x[:2].detach().cpu().numpy().copy()

class Observer(Pilot):
 @torch.no_grad()
 def start(self,agent,optimizer,envs,eval_envs):
  cfg=json.loads((self.work/'ADMISSION.json').read_text())
  assert not optimizer.state and cfg['training_steps_cap']==0
  ck=torch.load(cfg['parent_checkpoint'],weights_only=False,map_location='cpu')
  assert ck['steps']==8063232
  agent.load_state_dict(ck['model'],strict=True);agent.eval()
  get_infos=agent.get_action_and_value.__func__.__globals__['get_infos']
  u=eval_envs.unwrapped;assert not u._ready_curriculum_enabled
  with np.load(cfg['recording']) as f:
   original=torch.as_tensor(f['original_mean'],device=u.device)
   initial=f['original_initial_rgb'].copy()
  std=agent.actor_logstd.exp()[0,-1];out={};manifest={}
  for mode in ('original','plus','minus','sample','tighten'):
   random.seed(1922001);np.random.seed(1922001);torch.manual_seed(1922001);torch.cuda.manual_seed_all(1922001)
   rng=torch.Generator(device=u.device);rng.manual_seed(271128)
   obs,info=eval_envs.reset(seed=223011);assert np.array_equal(arr(obs['rgb_0']),initial[:2])
   starts=[-1,-1];initial_c=[0.,0.];streak=[0,0];first=[-1,-1];lock=[0.,0.];prev=[0.,0.]
   rows=[]
   for t in range(299):
    axis,_=u._pen_long_axis_world()
    dist=effective_distance(u.agent.tcp_pos-info['grasp_target'],axis,.0025)
    gate=(dist<=.005)&(info['approach_down_score']>=.95)&(info['tcp_jaw_to_pen_perp_score']>=.90)
    act=original[t].clone()
    mu=agent.get_action(obs,None,True)
    value=agent.get_value(obs,get_infos('RM75_PenInHolderV152Std-v1',info)).reshape(-1)
    row=dict(pre_gate=arr(gate),preheld=arr(info['is_grasped']),pre_c=arr(info['gripper_closed_fraction']),mu=arr(mu[:,-1]),v=arr(value),tcp=arr(u.agent.tcp_pos),pen=arr(u.pen.pose.raw_pose))
    for i in range(2):
     streak[i]=streak[i]+1 if bool(gate[i]) else 0
     if starts[i]<0 and streak[i]>=3:starts[i]=t;initial_c[i]=float(info['gripper_closed_fraction'][i])
     if starts[i]<0:continue
     if mode in ('plus','minus'):act[i,-1]=original[t,i,-1]+(std if mode=='plus' else -std)
     elif mode=='sample':act[i,-1]=mu[i,-1]+std*torch.randn((),device=u.device,generator=rng)
     elif mode=='tighten':
      elapsed=t-starts[i]+1;phase=min(1.,elapsed/32.)
      if first[i]<0 and bool(info['is_grasped'][i]):
       first[i]=t;lock[i]=min(prev[i],float(info['gripper_closed_fraction'][i])+.003)
      c=initial_c[i]+(.75-initial_c[i])*phase**2*(3-2*phase)+min(.14,max(0,elapsed-32)*.0025)
      if first[i]>=0:c=min(.89,lock[i]+min(.03,.0015*(t-first[i]+1)))
      prev[i]=c;act[i,-1]=2*c-1
    assert torch.equal(act[:,:7],original[t,:,:7]);row['action']=arr(act[:,-1])
    obs,r,term,trunc,info=eval_envs.step(act);assert not term.any() and not trunc.any()
    acq=~(info['is_grasped']|info['inserted_geometry']|info['placed_after_release']|info['success'])
    c=info['gripper_closed_fraction'].clamp(0,1)
    rd=readiness(dict(info,grasp_target_dist=info['ab_reward_distance']))
    terms=dict(early=-acq.float()*(1-rd)*c.square(),
      table=-3*info['arm_touching_table'].float()-info['touching_table'].float(),
      push=-4*acq.float()*(info['pregrasp_pen_xy_displacement']-.015).clamp(0,.15),
      empty=-acq.float()*((c-.975)/.025).clamp(0,1),
      gate=info['acquisition_readiness_consistency_delta'],bridge=info['ready_close_bridge'],
      unclean=info['unclean_acquisition_carry_credit_delta'],floor=info['clean_carry_floor_bridge_delta'],
      clearance=info['carry_clearance_credit_delta'],lift=info['physical_lift_delta'])
    for k,termval in terms.items():row['r_'+k]=arr(termval)/10
    row.update(reward=arr(r),c=arr(c),held=arr(info['is_grasped']),ready=arr(info['ab_reward_ready']),clean=arr(info['fit_acquisition_clean']),readiness=arr(rd),other_contact=arr(info['self_coll']|info['holder_unstable']))
    rows.append(row)
   data={k:np.stack([row[k] for row in rows]) for k in rows[0]}
   data.update(starts=starts,std=float(std),last_v=arr(agent.get_value(obs,get_infos('RM75_PenInHolderV152Std-v1',info)).reshape(-1)))
   assert starts==[161,177],starts
   p=self.dir/(mode+'.npz');np.savez_compressed(p,**data);manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
   self.write('SHARDS.json',manifest)
  self.write('COMPLETED.json',dict(shards=manifest,zero_updates=not bool(optimizer.state)))
  os._exit(0)
