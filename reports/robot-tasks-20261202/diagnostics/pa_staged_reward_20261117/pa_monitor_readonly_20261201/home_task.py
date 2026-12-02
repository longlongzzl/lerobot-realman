"""Isolated PA-A environment reward/metric patch; same observations/actions/network.
Reward starts at3 physical bilateral contact ticks; strict4cm success unchanged. Progress rewards new best overall L2 only.
Each joint earns a continuous current-position reward; no arrival latch.
Strict success: measured joint L2<.20rad, max speed<.20rad/s, 10 held frames.
"""
import torch
import std_patch
E=std_patch.Env
original_init=E._initialize_episode;original_evaluate=E.evaluate;original_reward=E.compute_dense_reward
def init(self,idx,options):
 original_init(self,idx,options)
 if hasattr(self,"motion_peak"):self.motion_peak[idx]=float("inf")
 if hasattr(self,"_legacy_streak"):
  self._legacy_streak[idx]=0;self._legacy_ever[idx]=False
 if not hasattr(self,'_home_tick') or len(self._home_tick)!=self.num_envs:
  self._home_tick=torch.full((self.num_envs,),-1,device=self.device,dtype=torch.long)
  self._home_streak=torch.zeros_like(self._home_tick)
  self._home_ever=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
  self._home_best_l2=torch.full((self.num_envs,),float('inf'),device=self.device)
  self._home_previous_hold=torch.zeros_like(self._home_ever)
  self._home_cover=torch.zeros(self.num_envs,device=self.device)
  self._home_event=torch.zeros_like(self._home_ever)
 self._home_tick[idx]=-1;self._home_streak[idx]=0;self._home_ever[idx]=False
 self._home_best_l2[idx]=float('inf');self._home_previous_hold[idx]=False
 self._home_cover[idx]=0;self._home_event[idx]=False
def evaluate(self):
 info=original_evaluate(self)
 err=(self.agent.robot.get_qpos()[:,:7]-self.rest_qpos[:7]).abs()
 l2=err.norm(dim=-1);raw_speed=self.agent.robot.get_qvel()[:,:7].abs().amax(-1)
 # The peak of all five 100Hz position differences, not endpoint averaging.
 speed=torch.full_like(raw_speed,float('inf'))
 if getattr(self,'motion_observer_enabled',True) and len(getattr(self,'motion_positions',[]))==self._sim_steps_per_control:
  speed=self.motion_peak.clone()
 speed=torch.where(self._elapsed_steps>0,speed,torch.full_like(speed,float('inf')))
 held=info['current_hold'] & (info['grasp_hold_steps']>=3) & info['lift_ever']
 held &= torch.isfinite(err).all(-1)&torch.isfinite(speed)
 height=self.cube.pose.p[:,2]-self._initial_z
 reward_held=info['grasp_bilateral_contact'] & (info['grasp_hold_steps']>=3)
 reward_held &= ~info['touching_table'] & torch.isfinite(height)
 reward_held &= torch.isfinite(err).all(-1)&torch.isfinite(speed)
 tick=self._elapsed_steps;fresh=tick>self._home_tick
 continuous=fresh & (tick==self._home_tick+1) & (tick>0)
 current=held & (l2<.20)&(speed<.20)
 if not hasattr(self,'_legacy_streak') or len(self._legacy_streak)!=self.num_envs:
  self._legacy_streak=torch.zeros_like(self._home_tick);self._legacy_ever=torch.zeros_like(self._home_ever)
 legacy_current=held&(l2<.20)&(raw_speed<.20)
 legacy_streak=torch.where(legacy_current&(tick>0),torch.where(continuous,self._legacy_streak,0)+1,0)
 self._legacy_streak=torch.where(fresh,legacy_streak,self._legacy_streak)
 self._legacy_ever|=fresh&(self._legacy_streak>=10)
 streak=torch.where(current & (tick>0),torch.where(continuous,self._home_streak,0)+1,0)
 event=(streak>=10)&~self._home_ever
 # Global best prevents paying for joint improvements when total distance grows.
 cover=torch.where(continuous&reward_held&self._home_previous_hold&torch.isfinite(self._home_best_l2),(self._home_best_l2-l2).clamp(0,.05),0)
 self._home_streak=torch.where(fresh,streak,self._home_streak)
 self._home_event=torch.where(fresh,event,self._home_event)
 self._home_ever |= fresh&event
 self._home_cover=torch.where(fresh,cover,self._home_cover)
 self._home_best_l2=torch.where(fresh&reward_held,torch.minimum(self._home_best_l2,l2),self._home_best_l2)
 self._home_previous_hold=torch.where(fresh,reward_held,self._home_previous_hold)
 self._home_tick=torch.where(fresh,tick,self._home_tick)
 joint_score=(6./7.)*reward_held[:,None].float()*torch.exp(-2*torch.nan_to_num(err,nan=100.,posinf=100.,neginf=100.))
 info.update(home_abs_joint_error=err,home_joint_position=joint_score,home_error=l2,home_speed=speed,home_speed_raw=raw_speed,home_legacy_stable=legacy_current&(self._legacy_streak>=10),home_legacy_ever=self._legacy_ever.clone(),home_speed_protocol="peak_100Hz_position_difference_v1",home_valid_hold=held,home_reward_hold=reward_held,home_height=height,home_current=current,
             home_stable=current&(self._home_streak>=10),home_ever=self._home_ever.clone(),
             home_event=self._home_event.clone(),home_cover=self._home_cover.clone(),success=self._home_ever.clone())
 return info
def terms(info):
 e=torch.nan_to_num(info['home_error'],nan=100.,posinf=100.,neginf=100.)
 held=info['home_reward_hold'].float()
 speed=torch.nan_to_num(info['home_speed'],nan=100.,posinf=100.,neginf=100.).abs()
 # Broad attraction at large errors, precise attraction near rest, bounded first-time progress.
 return dict(return_broad=6*held*torch.exp(-.5*e),return_precise=6*held*torch.exp(-2*e),
             return_joint_position=info['home_joint_position'].sum(-1),return_progress=24*held*info['home_cover'],return_event=8*info['home_event'].float(),
             return_brake=-.4*held*(e<=.35).float()*(speed/.3).clamp(0,2))
def reward(self,obs,action,info):
 old=original_reward(self,obs,action,info)
 # Preserve grasp/lift/contact/approach terms exactly; replace only old tiny return bonus.
 self.home_reward_terms=terms(info)
 return old-info['home_reward']+sum(self.home_reward_terms.values())
E._initialize_episode=init;E.evaluate=evaluate;E.compute_dense_reward=reward

# V2: retain actual table-contact/force costs; remove the airborne descent barrier.
_before_airborne_fix=E.compute_dense_reward
def repaired_reward(self,obs,action,info):
 result=_before_airborne_fix(self,obs,action,info)
 correction=(~info['touching_table']).float()*info['approach_penalty']
 self.airborne_descent_correction=correction
 return result+correction
E.compute_dense_reward=repaired_reward

from motion_observer import install
install(E)


# V5 candidate: measured premature-empty closure cost, no positive action shaping.
from empty_close_reward import empty_close_penalty
_before_empty_close_cost=E.compute_dense_reward
def empty_close_repaired_reward(self,obs,action,info):
 result=_before_empty_close_cost(self,obs,action,info)
 self.empty_close_cost=empty_close_penalty(info)
 return result+self.empty_close_cost
E.compute_dense_reward=empty_close_repaired_reward


# V7: acquisition first; same actor later receives exclusive reach/HOME shaping.
from staged_reward import compose as compose_staged_reward
_before_staged_reward=E.compute_dense_reward

def acquisition_first_reward(self,obs,action,info):
 result=_before_staged_reward(self,obs,action,info)
 original_home=dict(self.home_reward_terms)
 acquisition=result-sum(original_home.values())
 distance=torch.linalg.norm(self._get_object_grasp_point()-self.agent.tcp_pos,dim=-1)
 valid=torch.isfinite(distance)&torch.isfinite(info['home_height'])
 reach=torch.where(valid,1-torch.tanh(5*torch.nan_to_num(distance,nan=100.,posinf=100.,neginf=100.)),torch.zeros_like(distance))
 mode=getattr(self,'reward_training_stage','acquire')
 result,self.home_reward_terms,removed=compose_staged_reward(acquisition,reach,info['home_reward_hold'],original_home,mode)
 self.staged_reward_components=dict(acquisition=acquisition,reach_removed=removed,training_stage=mode)
 return result

E.compute_dense_reward=acquisition_first_reward


from held_lift_reward import held_lift_bonus

_before_held_lift_bonus = E.compute_dense_reward

def reward_with_held_lift_bonus(self, obs, action, info):
    original = _before_held_lift_bonus(self, obs, action, info)
    bonus = held_lift_bonus(info["home_height"], info["grasp_bilateral_contact"])
    self.staged_reward_components["acquisition"] = self.staged_reward_components["acquisition"] + bonus
    self.staged_reward_components["held_lift_bonus"] = bonus
    return original + bonus

E.compute_dense_reward = reward_with_held_lift_bonus
