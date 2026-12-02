"""Self-contained closing task. Reuses OpenDoor assets/sensors, not CloseDoor patches.

Contact-zone distance is a TCP proxy, not a contact manifold coordinate.
No controller limits, actions, friction or hinge drives are changed here.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from sapien.render import RenderBodyComponent
from transforms3d.euler import euler2quat
from mani_skill.utils.structs.pose import Pose
from mani_skill.envs.utils import randomization
from mani_skill.utils.registration import register_env
from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras.RM75_open_door import RM75OpenDoorEnv


def panel_geometry(urdf_path):
    """Derive a push target from the actual panel mesh and handle-query X/Z.

    +local-Y force gives positive hinge torque; pushing FROM +Y toward -Y
    closes this positive-Z hinge. Use the +Y panel face, not a far-side point.
    Reject incompatible assets rather than silently using guessed geometry.
    """
    path=Path(urdf_path)
    tree=ET.parse(path).getroot()
    hinge=tree.find("joint[@name='door_hinge']")
    if hinge.find('axis').attrib['xyz'].split()!=['0','0','1']:
        raise ValueError('Expected +Z door hinge')
    visual=tree.find("link[@name='door']/visual")
    origin=visual.find('origin')
    rpy=np.fromstring(origin.attrib.get('rpy','0 0 0'),sep=' ')
    if not np.allclose(rpy,0):raise ValueError('Rotated panel mesh unsupported')
    offset=np.fromstring(origin.attrib.get('xyz','0 0 0'),sep=' ')
    mesh=path.parent/visual.find('geometry/mesh').attrib['filename']
    vertices=np.array([list(map(float,line.split()[1:4])) for line in mesh.read_text().splitlines() if line.startswith('v ')])
    scale=np.fromstring(visual.find('geometry/mesh').attrib.get('scale','1 1 1'),sep=' ')
    lo=(vertices*scale+offset).min(0);hi=(vertices*scale+offset).max(0)
    handle=np.fromstring(tree.find("joint[@name='handle_joint']/origin").attrib['xyz'],sep=' ')
    query=np.fromstring(tree.find("joint[@name='handle_query_joint']/origin").attrib['xyz'],sep=' ')
    target=handle+query
    target[1]=hi[1]
    if not (lo[0]+.005<target[0]<hi[0]-.005 and lo[2]+.005<target[2]<hi[2]-.005):
        raise ValueError(f'Handle-zone projection outside panel: {target}, {lo}, {hi}')
    return target.astype(np.float32),lo,hi


@register_env('RM75CloseDoorRewrite-v1',max_episode_steps=400)
class RM75CloseDoorRewriteEnv(RM75OpenDoorEnv):
    FINGER_NAMES=frozenset(('gripper_Left_1_Link','gripper_Left_Support_Link',
        'gripper_Left_2_Link','gripper_Right_1_Link','gripper_Right_Support_Link',
        'gripper_Right_2_Link','left_pad','right_pad'))

    def __init__(self,*args,close_spawn_center=(.2,.25),close_xy_radius=.075,
                 close_angle_range_deg=(35.,75.),**kwargs):
        self.close_spawn_center=tuple(map(float,close_spawn_center))
        self.close_xy_radius=float(close_xy_radius)
        self.close_angle_range_deg=tuple(map(float,close_angle_range_deg))
        if len(self.close_spawn_center)!=2 or not np.isfinite(self.close_spawn_center).all():raise ValueError('Invalid center')
        if not 0<=self.close_xy_radius<=.10:raise ValueError('XY radius must be within 0..0.10m')
        if not 3<self.close_angle_range_deg[0]<=self.close_angle_range_deg[1]<=85:raise ValueError('Invalid open-angle range')
        # Saved open-task states are deliberately not part of the close reset.
        for key in ('reset_state_path_anywhere','reset_state_path_near_grasp',
                    'reset_state_path_grasped','reset_state_path_near_goal'):
            kwargs[key]=''
        kwargs['reset_state_ratio']=0.
        self.push_local_np,self.panel_lo,self.panel_hi=panel_geometry(self.DOOR_URDF)
        super().__init__(*args,**kwargs)

    @staticmethod
    def _name(link):return link.name.split('-')[0]

    def _load_scene(self,options):
        super()._load_scene(options)
        self.finger_links=[x for x in self.agent.robot.links if self._name(x) in self.FINGER_NAMES]
        self.other_links=[x for x in self.agent.robot.links if self._name(x) not in self.FINGER_NAMES]
        if not self.finger_links:raise RuntimeError('No gripper contact links found')
        self._roi_registry={};self._segmentation_ids_by_roi={}
        self.register_roi_links('gripper',self.finger_links)
        self.register_roi('object',self.handle_link)
        self.register_roi('hanlde_link',self.handle_link)

    def _randomize_door_colors(self):
        super()._randomize_door_colors()
        if not self.domain_randomization:return
        for i,obj in enumerate(self.handle_link._objs):
            rb=obj.entity.find_component_by_type(RenderBodyComponent)
            if rb is None:continue
            rng=self._batched_episode_rng[i]
            scalar=lambda a,b:float(np.asarray(rng.uniform(low=a,high=b)).reshape(-1)[0])
            color=[scalar(.02,.35) for _ in range(3)]+[1.]
            rough=scalar(.15,.8);metal=scalar(0,1);spec=scalar(.05,.8)
            for shape in rb.render_shapes:
                for part in shape.parts:
                    part.material.set_base_color(color);part.material.set_base_color_texture(None)
                    part.material.roughness=rough;part.material.metallic=metal;part.material.specular=spec

    def _apply_door_lock_constraint(self):
        pass  # Never teleport qpos or reuse the open-task latch constraint.

    def _get_handle_query_pos(self):
        # Parent observation/private-info code now uses the SAME close target.
        transform=self.door_link.pose.to_transformation_matrix()
        point=torch.as_tensor(self.push_local_np,device=self.device,dtype=transform.dtype)
        return transform[:,:3,3]+torch.matmul(transform[:,:3,:3],point)

    def _force(self,sources,targets):
        maximum=torch.zeros(self.num_envs,device=self.device)
        for source in sources:
            for target in targets:
                if target is None:continue
                force=self.scene.get_pairwise_contact_forces(source,target)
                if force is None:raise RuntimeError('Contact query unexpectedly unavailable')
                magnitude=torch.linalg.norm(force,dim=-1).reshape(self.num_envs,-1).amax(-1)
                maximum=torch.maximum(maximum,magnitude)
        return maximum

    def _buffers(self):
        if hasattr(self,'_rewrite_stamp'):return
        for key in ('prev_angle','prev_distance','prev_return','contribution'):
            setattr(self,'_rewrite_'+key,torch.zeros(self.num_envs,device=self.device))
        for key in ('contact_seen','closed','close_paid','success_paid','prev_valid',
                    'contact_event','close_event','success_event','prior_return','return_gate'):
            setattr(self,'_rewrite_'+key,torch.zeros(self.num_envs,device=self.device,dtype=torch.bool))
        self._rewrite_hold=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self._rewrite_stamp=torch.full((self.num_envs,),-1,device=self.device,dtype=torch.long)
        self._rewrite_delta_distance=torch.zeros(self.num_envs,device=self.device)
        self._rewrite_delta_angle=torch.zeros(self.num_envs,device=self.device)
        self._rewrite_delta_return=torch.zeros(self.num_envs,device=self.device)
        self._rewrite_home=self.agent.controller.controllers['arm'].qpos.detach().clone()

    def _initialize_episode(self,env_idx,options):
        # Setters consume ONLY selected rows while ManiSkill's reset mask is active.
        # Do not inherit OpenDoor's full-batch writes during a partial reset.
        self.spawn_box_pos=list(self.close_spawn_center)
        self.spawn_box_half_size=self.close_xy_radius
        ids=env_idx.long().flatten()
        count=len(ids)
        with torch.device(self.device):
            self.table_scene.initialize(ids)
            table_q=randomization.random_quaternions(count,lock_x=True,lock_y=True,
                bounds=(np.pi/2-np.pi/6,np.pi/2+np.pi/6))
            self.table_scene.table.set_pose(Pose.create_from_pq(
                p=[.617,.1,-.9196429],q=table_q,device=self.device))
            self.agent.robot.set_pose(Pose.create_from_pq(
                p=[0,0,0],q=euler2quat(0,0,np.pi/2),device=self.device))
            robot_q=self.rest_qpos.unsqueeze(0).expand(count,-1).clone()
            robot_q+=torch.randn_like(robot_q)*self.robot_init_qpos_noise
            self.agent.robot.set_qpos(robot_q)
            self.agent.robot.set_qvel(torch.zeros_like(robot_q))
            xyz=torch.zeros((count,3),device=self.device)
            xyz[:,:2]=torch.tensor(self.close_spawn_center,device=self.device)
            xyz[:,:2]+=(torch.rand((count,2),device=self.device)*2-1)*self.close_xy_radius
            door_q=randomization.random_quaternions(count,lock_x=True,lock_y=True,
                bounds=(np.pi-np.pi/12,np.pi+np.pi/12))
            self.door.set_pose(Pose.create_from_pq(p=xyz,q=door_q,device=self.device))
            if getattr(self,'camera_mount',None) is not None:
                self.camera_mount.set_pose(self.sample_camera_poses(n=count))
        self._buffers()
        index=int(torch.as_tensor(self.door_joint.active_index).flatten()[0])
        q=torch.zeros_like(self.door.qpos[ids]);v=torch.zeros_like(q)
        low,high=np.deg2rad(self.close_angle_range_deg)
        angles=torch.empty(len(ids),device=self.device).uniform_(low,high,
            generator=getattr(self,'_reset_state_generator',None))
        q[:,index]=angles
        self.door.set_qpos(q);self.door.set_qvel(v)
        if self.scene.gpu_sim_enabled:
            self.scene._gpu_apply_all();self.scene.px.gpu_update_articulation_kinematics();self.scene._gpu_fetch_all()
        for key,value in vars(self).items():
            if key.startswith('_rewrite_') and torch.is_tensor(value):value[ids]=0
        self._rewrite_stamp[ids]=-1
        self._rewrite_home[ids]=self.agent.controller.controllers['arm'].qpos[ids].detach()
        self._rewrite_prev_angle[ids]=self._get_door_joint_angle()[ids].abs().detach()
        self._rewrite_prev_distance[ids]=torch.linalg.norm(self.agent.tcp_pos-self._get_handle_query_pos(),dim=-1)[ids].detach()

    def evaluate(self):
        info={'self_coll':self.check_arm_self_collision(),
              'handle_angle':self._get_handle_joint_angle()}
        self._buffers()
        angle=self._get_door_joint_angle().abs()
        index=int(torch.as_tensor(self.door_joint.active_index).flatten()[0])
        speed=self.door.qvel[:,index].abs()
        target=self._get_handle_query_pos()
        distance=torch.linalg.norm(self.agent.tcp_pos-target,dim=-1)
        panel=self._force(self.finger_links,[self.door_link])
        handle=self._force(self.finger_links,[self.handle_link])
        arm_force=self._force(self.other_links,list(self.door.links))
        door_force=self._force(list(self.agent.robot.links),list(self.door.links))
        table_force=self._force(list(self.agent.robot.links),[self.table_scene.table])
        off_zone=(panel>=.2)&(distance>.10)
        unsafe=(arm_force>=1.)|(table_force>=.2)|info['self_coll']
        valid=((handle>=.2)|((panel>=.2)&(distance<=.10)))&~off_zone&~unsafe
        arm=self.agent.controller.controllers['arm']
        error=(arm.qpos-self._rewrite_home).abs()
        rest=error.norm(dim=-1);arm_speed=arm.qvel.abs().amax(-1)
        stopped=(angle<=np.deg2rad(3))&(speed<=.15)
        released=door_force<.05
        step=self._elapsed_steps.to(dtype=self._rewrite_stamp.dtype)
        fresh=(step!=self._rewrite_stamp)
        moving=fresh&(step>0)
        for name in ('contact_event','close_event','success_event'):
            getattr(self,'_rewrite_'+name)[fresh]=False
        # Transition calculations happen once per actual environment step,
        # not each evaluate()/get_info()/reward call.
        da=self._rewrite_prev_angle-angle
        credit=valid|self._rewrite_prev_valid  # one-step grace for release/inertia
        self._rewrite_delta_angle[fresh]=(torch.relu(da)*credit.float()-torch.relu(-da))[fresh]
        self._rewrite_delta_distance[fresh]=(self._rewrite_prev_distance-distance)[fresh]
        self._rewrite_delta_return[fresh]=(self._rewrite_prev_return-rest)[fresh]
        for name in ('delta_angle','delta_distance','delta_return'):
            getattr(self,'_rewrite_'+name)[fresh&~moving]=0.
        self._rewrite_contact_event |= moving&valid&~self._rewrite_contact_seen
        self._rewrite_contact_seen |= moving&valid
        self._rewrite_contribution += torch.where(moving,torch.relu(da)*credit.float(),0.)
        close_ok=stopped&(self._rewrite_contribution>=np.deg2rad(1))&~unsafe
        self._rewrite_hold[moving]=torch.where(close_ok,self._rewrite_hold+1,0)[moving]
        confirmed=self._rewrite_hold>=3
        self._rewrite_close_event |= moving&confirmed&~self._rewrite_close_paid
        self._rewrite_close_paid |= self._rewrite_close_event
        self._rewrite_closed |= moving&confirmed
        self._rewrite_closed[moving&(angle>np.deg2rad(5))]=False
        return_phase=self._rewrite_closed&stopped
        self._rewrite_return_gate[fresh]=(return_phase&self._rewrite_prior_return)[fresh]
        success=return_phase&released&(rest<.20)&(error.amax(-1)<.10)&(arm_speed<.10)&~unsafe
        self._rewrite_success_event |= moving&success&~self._rewrite_success_paid
        self._rewrite_success_paid |= self._rewrite_success_event
        info.update(success=success,close_success=return_phase,closed_and_returned=success,
            door_angle=angle,door_closed=stopped,door_stopped=speed<=.15,
            door_opened=torch.zeros_like(success),handle_pos=target,
            tcp_to_handle_dist=distance,close_target_pos=target,
            close_target_zone=distance<=.10,valid_handle_contact=valid,
            gripper_door_contact=(torch.maximum(panel,handle)>=.2),
            gripper_handle_contact=handle>=.2,gripper_panel_contact=panel>=.2,
            off_target_panel_contact=off_zone,forbidden_arm_door_contact=arm_force>=1.,
            forbidden_arm_door_force=arm_force,robot_table_contact=table_force>=.2,
            gentle_contact_force=torch.maximum(door_force,table_force),
            return_phase=return_phase,return_distance=rest,gripper_released=released,
            actual_arm_speed_max=arm_speed,close_completed_once=self._rewrite_closed.clone(),
            close_contributed_angle=self._rewrite_contribution.clone(),
            close_contact_event=self._rewrite_contact_event.clone(),
            close_event=self._rewrite_close_event.clone(),
            close_success_event=self._rewrite_success_event.clone(),
            close_distance_delta=self._rewrite_delta_distance.clone(),
            close_angle_delta=self._rewrite_delta_angle.clone(),
            close_return_delta=self._rewrite_delta_return.clone(),
            close_prior_return=self._rewrite_return_gate.clone())
        # Updating these on repeated evaluation is harmless; event/delta caches
        # remain unchanged until the next actual step.
        self._rewrite_prev_angle[fresh]=angle[fresh].detach()
        self._rewrite_prev_distance[fresh]=distance[fresh].detach()
        self._rewrite_prev_return[fresh]=rest[fresh].detach()
        self._rewrite_prev_valid[fresh]=valid[fresh]
        self._rewrite_prior_return[fresh]=return_phase[fresh]
        self._rewrite_stamp[fresh]=step[fresh]
        return info

    def compute_dense_reward(self,obs,action,info):
        closing=(~info['return_phase']).float()
        returning=(info['return_phase']&info['close_prior_return']).float()
        terms={
            'approach':10.*info['close_distance_delta']*closing,
            'contact':2.*info['close_contact_event'].float(),
            'angle':20.*info['close_angle_delta'],
            'closed':8.*info['close_event'].float(),
            'return':4.*info['close_return_delta']*returning,
            'success':15.*info['close_success_event'].float(),
            'off_zone':-2.*info['off_target_panel_contact'].float(),
            'arm_contact':-4.*info['forbidden_arm_door_contact'].float(),
            'table':-2.*info['robot_table_contact'].float(),
            'self':-2.*info['self_coll'].float(),
            'release':-.1*(info['return_phase']&~info['gripper_released']).float(),
            'time':-.01*(~info['success']).float(),
            'force':-.5*((info['gentle_contact_force']-25.)/15.).clamp(0,2).square(),
        }
        info['close_reward_terms']=terms
        return sum(terms.values())

    def compute_normalized_dense_reward(self,obs,action,info):
        return self.compute_dense_reward(obs,action,info)/9.
