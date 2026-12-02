"""Reach the real handle only; no closing/return reward or phase machine."""
import torch
from mani_skill.utils.registration import register_env
from .RM75_close_door_rewrite import RM75CloseDoorRewriteEnv

TASK_ID='RM75ReachHandle-v14'

@register_env(TASK_ID,max_episode_steps=400)
class RM75ReachHandleEnv(RM75CloseDoorRewriteEnv):
    # Reuse v13's scene, three ROIs, randomization and tested masked reset only.
    def _get_handle_query_pos(self):
        # Original moving handle query, NOT the projected door-panel push point.
        return self.handle_query_link.pose.p

    def evaluate(self):
        target=self._get_handle_query_pos()
        distance=torch.linalg.norm(self.agent.tcp_pos-target,dim=-1)
        handle_force=self._force(self.finger_links,[self.handle_link])
        panel_force=self._force(self.finger_links,[self.door_link])
        arm_force=self._force(self.other_links,list(self.door.links))
        table_force=self._force(list(self.agent.robot.links),[self.table_scene.table])
        door_force=self._force(list(self.agent.robot.links),list(self.door.links))
        self_collision=self.check_arm_self_collision()
        excessive=torch.maximum(door_force,table_force)>25.
        unsafe=(arm_force>=1.)|(table_force>=.2)|self_collision|excessive
        # Proximity alone is NEVER successful. Actual gripper/handle contact is.
        contact=handle_force>=.2
        success=contact&~unsafe
        return dict(success=success,reach_success=success,
            reach_distance=distance,tcp_to_handle_dist=distance,handle_pos=target,
            handle_angle=self._get_handle_joint_angle(),door_angle=self._get_door_joint_angle().abs(),
            gripper_handle_contact=contact,valid_handle_contact=success,
            gripper_panel_contact=panel_force>=.2,
            gripper_door_contact=torch.maximum(handle_force,panel_force)>=.2,
            handle_contact_force=handle_force,forbidden_arm_door_contact=arm_force>=1.,
            forbidden_arm_door_force=arm_force,robot_table_contact=table_force>=.2,
            self_coll=self_collision,gentle_contact_force=torch.maximum(door_force,table_force))

    def compute_dense_reward(self,obs,action,info):
        terms={
            'proximity':1.-torch.tanh(5.*info['reach_distance']),
            'handle_contact':info['success'].float(),
            'arm_contact':-4.*info['forbidden_arm_door_contact'].float(),
            'table':-2.*info['robot_table_contact'].float(),
            'self':-2.*info['self_coll'].float(),
            'force':-.5*((info['gentle_contact_force']-25.)/15.).clamp(0,2).square(),
        }
        info['reach_reward_terms']=terms
        return sum(terms.values())

    def compute_normalized_dense_reward(self,obs,action,info):
        # Match the reach-only scale, not v13's full-task division by 9.
        return self.compute_dense_reward(obs,action,info)
