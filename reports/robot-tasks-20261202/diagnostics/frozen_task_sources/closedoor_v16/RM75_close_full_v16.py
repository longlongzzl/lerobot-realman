"""Full closing + release + return; safe v15 resets, unchanged 3-ROI vision."""
import numpy as np
import torch
from mani_skill.utils.registration import register_env
from .RM75_reach_handle_v15 import RM75ReachHandleV15Env

TASK_ID='RM75CloseDoorFull-v16'

@register_env(TASK_ID,max_episode_steps=400)
class RM75CloseFullV16Env(RM75ReachHandleV15Env):
    def evaluate(self):
        self._buffers()
        angle=self._get_door_joint_angle().abs()
        index=int(torch.as_tensor(self.door_joint.active_index).flatten()[0])
        speed=self.door.qvel[:,index].abs()
        target=self._get_handle_query_pos()
        distance=(self.agent.tcp_pos-target).norm(dim=-1)
        # Finger link origins are a proximity proxy, NOT a contact manifold.
        finger_points=torch.stack([x.pose.p for x in self.finger_links],1)
        zone_distance=(finger_points-target[:,None]).norm(dim=-1).amin(-1)
        panel=self._force(self.finger_links,[self.door_link])
        handle=self._force(self.finger_links,[self.handle_link])
        arm_force=self._force(self.other_links,list(self.door.links))
        door_force=self._force(list(self.agent.robot.links),list(self.door.links))
        table_force=self._force(list(self.agent.robot.links),[self.table_scene.table])
        self_coll=self.check_arm_self_collision()
        unsafe=(arm_force>=1.)|(table_force>=.2)|self_coll
        off_zone=(panel>=.2)&(zone_distance>.10)&(handle<.2)
        valid=((handle>=.2)|((panel>=.2)&(zone_distance<=.10)))&~unsafe
        arm=self.agent.controller.controllers['arm'];error=(arm.qpos-self._rewrite_home).abs()
        rest=error.norm(dim=-1);arm_speed=arm.qvel.abs().amax(-1)
        stopped=(angle<=np.deg2rad(3))&(speed<=.15)
        released=door_force<.05
        force=torch.maximum(door_force,table_force)
        step=self._elapsed_steps.to(self._rewrite_stamp.dtype)
        fresh=step!=self._rewrite_stamp;moving=fresh&(step>0)
        for name in ('contact_event','close_event','success_event'):
            getattr(self,'_rewrite_'+name)[fresh]=False
        da=self._rewrite_prev_angle-angle;credit=valid|self._rewrite_prev_valid
        self._rewrite_delta_angle[fresh]=(torch.relu(da)*credit.float()-torch.relu(-da))[fresh]
        self._rewrite_delta_distance[fresh]=(self._rewrite_prev_distance-distance)[fresh]
        self._rewrite_delta_return[fresh]=(self._rewrite_prev_return-rest)[fresh]
        for name in ('delta_angle','delta_distance','delta_return'):
            getattr(self,'_rewrite_'+name)[fresh&~moving]=0
        self._rewrite_contact_event|=moving&valid&~self._rewrite_contact_seen
        self._rewrite_contact_seen|=moving&valid
        self._rewrite_contribution+=torch.where(moving,torch.relu(da)*credit.float(),0.)
        close_ok=stopped&(self._rewrite_contribution>=np.deg2rad(1))&~unsafe&~off_zone
        self._rewrite_hold[moving]=torch.where(close_ok,self._rewrite_hold+1,0)[moving]
        confirmed=self._rewrite_hold>=3
        self._rewrite_close_event|=moving&confirmed&~self._rewrite_close_paid
        self._rewrite_close_paid|=self._rewrite_close_event
        self._rewrite_closed|=moving&confirmed
        self._rewrite_closed[moving&(angle>np.deg2rad(5))]=False
        returning=self._rewrite_closed&stopped
        self._rewrite_return_gate[fresh]=(returning&self._rewrite_prior_return)[fresh]
        success=returning&released&(rest<.20)&(error.amax(-1)<.10)&(arm_speed<.10)&~unsafe&(force<=50.)
        self._rewrite_success_event|=moving&success&~self._rewrite_success_paid
        self._rewrite_success_paid|=self._rewrite_success_event
        info=dict(success=success,close_success=returning,closed_and_returned=success,
            door_angle=angle,handle_angle=self._get_handle_joint_angle(),handle_pos=target,
            door_closed=stopped,door_stopped=speed<=.15,door_opened=torch.zeros_like(success),
            tcp_to_handle_dist=distance,reach_distance=distance,close_target_pos=target,
            close_target_zone=zone_distance<=.10,contact_zone_proxy_distance=zone_distance,
            valid_handle_contact=valid,gripper_door_contact=torch.maximum(panel,handle)>=.2,
            gripper_handle_contact=handle>=.2,gripper_panel_contact=panel>=.2,handle_contact_force=handle,
            off_target_panel_contact=off_zone,forbidden_arm_door_contact=arm_force>=1.,
            forbidden_arm_door_force=arm_force,robot_table_contact=table_force>=.2,self_coll=self_coll,
            gentle_contact_force=force,return_phase=returning,return_distance=rest,gripper_released=released,
            actual_arm_speed_max=arm_speed,close_completed_once=self._rewrite_closed.clone(),
            close_achieved_once=self._rewrite_close_paid.clone(),handle_contact_once=self._rewrite_contact_seen.clone(),
            close_contributed_angle=self._rewrite_contribution.clone(),
            close_contact_event=self._rewrite_contact_event.clone(),close_event=self._rewrite_close_event.clone(),
            close_success_event=self._rewrite_success_event.clone(),close_distance_delta=self._rewrite_delta_distance.clone(),
            close_angle_delta=self._rewrite_delta_angle.clone(),close_return_delta=self._rewrite_delta_return.clone(),
            close_prior_return=self._rewrite_return_gate.clone(),reset_draws=self.reset_draws.clone())
        for name,value in [('prev_angle',angle),('prev_distance',distance),('prev_return',rest),('prev_valid',valid),('prior_return',returning)]:
            getattr(self,'_rewrite_'+name)[fresh]=value[fresh].detach()
        self._rewrite_stamp[fresh]=step[fresh]
        return info

    def compute_dense_reward(self,obs,action,info):
        closing=(~info['return_phase']).float()
        returning=(info['return_phase']&info['close_prior_return']).float()
        terms=dict(
            proximity=.2*(1-torch.tanh(5*info['reach_distance']))*closing,
            approach=10*info['close_distance_delta']*closing,
            contact=2*info['close_contact_event'].float(),
            angle=20*info['close_angle_delta'],closed=8*info['close_event'].float(),
            return_progress=4*info['close_return_delta']*returning,
            return_proximity=.2*(1-torch.tanh(3*info['return_distance']))*info['return_phase'].float(),
            success=25*info['close_success_event'].float(),
            off_zone=-.2*info['off_target_panel_contact'].float(),
            arm_contact=-.4*info['forbidden_arm_door_contact'].float(),
            table=-.2*info['robot_table_contact'].float(),self=-.2*info['self_coll'].float(),
            release=-.01*(info['return_phase']&~info['gripper_released']).float(),
            time=-.01*(~info['success']).float(),
            force=-.05*((info['gentle_contact_force']-50)/15).clamp(0,2).square())
        info['close_reward_terms']=terms
        return sum(terms.values())

    def compute_normalized_dense_reward(self,obs,action,info):
        return self.compute_dense_reward(obs,action,info)
