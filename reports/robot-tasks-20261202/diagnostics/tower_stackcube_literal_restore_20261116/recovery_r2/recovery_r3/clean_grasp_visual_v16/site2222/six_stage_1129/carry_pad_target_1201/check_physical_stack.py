"""Headless PhysX test: move two kinematic RM75 fingers; boxes move only by contact."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import sapien
import torch
from full_task_contract import current_geometry, advance
from full_task_factory import record_ordered_outcome
from literal_two_placements import StackCubeTwoPlacements

def run(offsets=(0.,0.)):
    scene=sapien.Scene([sapien.physx.PhysxCpuSystem()])
    dt=.005
    scene.set_timestep(dt)
    mat=sapien.physx.PhysxMaterial(1.,1.,0.)
    base=Path('D:/codex_project/机器人/tmp/v127_gripper_assets/meshes')
    # Load mesh vertices directly into PhysX.
    rb=sapien.physx.PhysxRigidDynamicComponent
    def actor(name,pos,half=None,side=None):
        b=scene.create_actor_builder()
        if side:
            mesh=(base/(side+'_Support_Link.STL')).read_bytes()
            fmt=np.dtype([('normal','<f4',(3,)),('tri','<f4',(3,3)),('attr','<u2')])
            verts=np.unique(np.frombuffer(mesh[84:],dtype=fmt)['tri'].reshape(-1,3),axis=0)
            component=rb()
            component.kinematic=True
            component.attach(sapien.physx.PhysxCollisionShapeConvexMesh(verts,[1,1,1],mat))
            entity=sapien.Entity()
            entity.name=name
            entity.add_component(component)
            entity.pose=sapien.Pose(pos)
            scene.add_entity(entity)
        else:
            b.add_box_collision(half_size=half,material=mat,density=900)
            b.initial_pose=sapien.Pose(pos)
            entity=b.build_static(name) if name=='table' else b.build(name)
        raw=torch.zeros(1,7);raw[:,3]=1
        return NS(name=name,entity=entity,component=entity.find_component_by_type(rb),
                  pose=NS(raw_pose=raw,p=raw[:,:3],q=raw[:,3:]))
    floor=actor('table',[0,0,-.02],[.5,.5,.02])
    boxes=[actor(name,[x,0,size],[size]*3) for name,x,size in [('red',-.13,.020),('blue',.10,.025),('green',-.02,.015)]]
    red,blue,green=boxes
    fingers=[actor('left',[0,0,.3],side='Left'),actor('right',[0,0,.3],side='Right')]
    jaw=torch.zeros(1,13);limits=torch.zeros(1,13,2);limits[:,:,1]=.91
    contacts={}
    def force(a,b):
        v=contacts.get((a.name,b.name),np.zeros(3))
        return torch.tensor(v,dtype=torch.float32).reshape(1,3)
    def touching(links,obj):
        return torch.tensor([any(force(link,obj).norm()>.01 for link in links)])
    def held(obj):
        tests=[]
        for link,side in zip(fingers,(1,-1)):
            measured=force(link,obj)[0]
            size=measured.norm()
            axis=torch.tensor(link.entity.pose.to_transformation_matrix()[:3,1])*side
            tests.append((size>=.5) & ((axis*measured).sum()>=size*np.cos(np.deg2rad(95))))
        return torch.stack(tests).all().reshape(1)
    u=NS(_elapsed_steps=torch.zeros(1,dtype=torch.long),device='cpu',num_envs=1,
         physical_a=red,physical_b=blue,cube_c=green,gripper_links=fingers,table_scene=NS(table=floor),
         agent=NS(finger1_link=fingers[0],finger2_link=fingers[1],arm_joint_names=range(7),is_grasping=held,
                  robot=NS(links=fingers,get_qpos=lambda:jaw,get_qlimits=lambda:limits)),
         _compute_contact_mask=touching,scene=NS(get_pairwise_contact_forces=force))
    reward=StackCubeTwoPlacements(u)
    u._stack_pairs=reward
    u.compute_dense_reward=reward.reward
    count=torch.zeros(1,dtype=torch.long);last=count-1
    hist=[];samples=[];max_height=[0.,0.]
    pos=np.array([-.13,0,.14]);gap=.042
    def move(target,new_gap,nt):
        nonlocal pos,gap,count,last,contacts
        target=np.asarray(target);start=pos.copy();g=gap
        for k in range(1,10*nt+1):
            f=k/(10*nt);p=start*(1-f)+target*f;a=g+(new_gap-g)*f
            for link,sgn in zip(fingers,[1,-1]):
                off=np.array([sgn*(a+.0255),0,.051])
                q=[.70710678,-.70710678,0,0] if sgn==1 else [0,0,-.70710678,.70710678]
                link.component.set_kinematic_target(sapien.Pose((p+off).tolist(),q))
            scene.step()
            if k%10:continue
            contacts={}
            for contact in scene.get_contacts():
                i,j=[v.entity.name for v in contact.bodies]
                imp=sum((np.array(c.impulse) for c in contact.points),np.zeros(3))/dt
                contacts[i,j]=contacts.get((i,j),np.zeros(3))+imp;contacts[j,i]=-contacts[i,j]
            for body in fingers+boxes:
                pose=body.entity.pose
                body.pose.raw_pose[0]=torch.tensor(np.r_[pose.p,pose.q])
            touch=torch.stack([touching(fingers,obj) for obj in boxes],1)
            def vectors(attr):
                return torch.tensor(np.stack([getattr(b.component,attr) for b in boxes])).unsqueeze(0)
            info=current_geometry(torch.stack([b.pose.p for b in boxes],1),torch.stack([b.pose.q for b in boxes],1),
                                  vectors('linear_velocity'),vectors('angular_velocity'),touch,torch.tensor([bool(np.linalg.norm(target-start)/nt<.003)]))
            u._elapsed_steps+=1
            count,last,success=advance(count,last,u._elapsed_steps,info)
            info.update(success=success,gripper_cube_contacts=touch)
            jaw[:,7]=.91*(1-np.clip((a-.003)/(.042-.003),0,1))
            record_ordered_outcome(u,info,success)
            assert not info['success'] or info['physical_success']
            stage=int(reward.last_pair_rewards['stage'][0])
            if not hist or hist[-1]!=stage:hist.append(stage)
            samples.append([stage,bool(held(red)),bool(held(green)),bool(reward.last_pair_rewards['valid_release']),bool(reward.finished),bool(reward.last_pair_rewards['collision'])])
            max_height[:]=[max(max_height[i],float(obj.pose.p[0,2])) for i,obj in enumerate([red,green])]
        pos=target.copy();gap=new_gap
    move(pos,.042,6)
    landings=[]
    def place(obj,half,dest,pick_offset):
        x,y,z=obj.entity.pose.p
        y += pick_offset
        move([x,y,.14],.042,20)
        move([x,y,z+.004],.042,14)
        move(pos,half-.001,8)
        move([x,y,.15],half-.001,20)
        # Use the actual reward target and actual measured finger midpoint.
        # The kinematic actuator command is expressed in world coordinates.
        def pad_command(extra_height):
            s=reward.last_pair_rewards
            delta=(s['placement_pad_target']-s['pad_center'])[0].numpy().astype(float)
            delta[2]+=extra_height
            return pos+delta
        assert reward.carrying.item()
        s=reward.last_pair_rewards
        observed=(s['pad_center'][0]-obj.pose.p[0]).numpy().copy()
        delta=(s['placement_pad_target'][0].numpy()-dest.pose.p[0].numpy()).copy()
        transit=pad_command(.045)
        transit[2]=.15
        move(transit,half-.001,24)
        move(pad_command(.007),half-.001,18)
        assert reward.carrying.item()
        ideal_z=dest.pose.p[0,2].item()+half+(.025 if obj is red else .020)
        xy_error=float(np.linalg.norm(obj.pose.p[0,:2].numpy()-dest.pose.p[0,:2].numpy()))
        z_error=float(obj.pose.p[0,2])-ideal_z
        assert xy_error < (.020 if obj is red else .010) and -.004<=z_error<=.015
        assert np.linalg.norm(delta[:2]-observed[:2]) < .003
        landings.append(dict(block=obj.name,pick_offset_mm=round(1000*pick_offset,2),
            observed_pad_offset_xy_mm=(observed[:2]*1000).round(3).tolist(),
            target_pad_offset_xy_mm=(delta[:2]*1000).round(3).tolist(),
            object_xy_error_before_open_mm=round(xy_error*1000,3),object_z_error_before_open_mm=round(z_error*1000,3)))
        move(pos,.042,8)
        move([pos[0],pos[1],.19],.042,12)
        move(pos,.042,23)
    place(red,.02,blue,offsets[0])
    place(green,.015,red,offsets[1])
    return dict(landings=landings,sequence=hist,held_ticks=[sum(s[i] for s in samples) for i in (1,2)],max_center_z=max_height,
                final_positions=[b.entity.pose.p.tolist() for b in boxes],handed_off=bool(u._released_lower.ready),
                full_stable20=bool(reward.last_pair_rewards['full_ordered']),clean_releases=sum(s[3] for s in samples),
                collision_ticks=sum(s[5] for s in samples),control_steps=len(samples))
if __name__=='__main__':
    result=run();print(json.dumps(result))
    assert result['handed_off'] and result['full_stable20'] and result['sequence']==[1,2,3,4,5,6]
    assert result['collision_ticks']==0 and min(result['max_center_z'])>.10




