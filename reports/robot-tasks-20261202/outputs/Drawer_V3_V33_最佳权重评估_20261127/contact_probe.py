"""Read-only, per-physics-step pair forces for the native frozen V3 actor."""
import json
import numpy as np
import torch


class ContactProbe:
    def __init__(self,env):
        self.env=env
        targets=[('横杆',env.handle_link),('上抽屉',env.upper_drawer_link),('下抽屉',env.lower_drawer_link),
                 ('柜框',env.frame_link),('桌面',env.table_scene.table)]
        for name,label in [('left_handle_post','左支柱'),('right_handle_post','右支柱')]:
            if name in env.door.links_map:targets.append((label,env.door.links_map[name]))
        fingers={link.name for link in env.gripper_links}
        tips={env.agent.finger1_link.name,env.agent.finger2_link.name}
        pairs=[];self.labels=[]
        for robot in env.agent.robot.links:
            if not robot._objs[0].get_collision_shapes():continue
            part='指端' if robot.name in tips else ('手指连杆' if robot.name in fingers else
                  ('手掌' if robot.name.startswith(('gripper','flange')) else '机械臂'))
            for label,link in targets:
                if robot.name=='base_link' and label=='桌面':continue
                assert len(robot._bodies)==len(link._bodies)==env.num_envs
                pairs.extend(zip(robot._bodies,link._bodies))
                self.labels.append((part,robot.name,label))
        self.query=env.scene.px.gpu_create_contact_pair_impulse_query(pairs)
        self.samples=[];self.forces=[];self.geometry=[]
        self.original=env._after_simulation_step
        env._after_simulation_step=self.after_step

    def after_step(self):
        self.original()
        b=self.env
        b.scene.px.gpu_query_contact_pair_impulses(self.query)
        impulse=self.query.cuda_impulses.torch().reshape(len(self.labels),b.num_envs,3)
        # Solver impulses divided by the physics dt give step-average forces in N.
        self.samples.append(torch.linalg.vector_norm(impulse,dim=-1).T.contiguous()*b.sim_freq)

    def finish_control(self):
        b=self.env
        assert len(self.samples)==b.sim_freq//b.control_freq
        self.forces.append(torch.stack(self.samples).cpu().numpy())
        self.samples=[]
        l=b.agent.finger1_pad.pose.p;r=b.agent.finger2_pad.pose.p
        palm=b.agent.robot.links_map['gripper_base_link'].pose.p
        center=(l+r)/2
        up=torch.nn.functional.normalize(palm-center,dim=-1)
        closing=torch.nn.functional.normalize(r-l,dim=-1)
        handle=b.handle_link.pose.to_transformation_matrix()
        tilt=torch.rad2deg(torch.acos(up[:,2].clamp(-1,1)))
        jaw_bar=torch.rad2deg(torch.acos((closing*handle[:,:3,0]).sum(1).abs().clamp(0,1)))
        self.geometry.append(torch.stack([tilt,jaw_bar],dim=-1).cpu().numpy())

    def finish_episode(self,path):
        self.env._after_simulation_step=self.original
        force=np.stack(self.forces);angles=np.stack(self.geometry)
        assert np.isfinite(force).all() and np.isfinite(angles).all()
        np.savez_compressed(path,force_n=force,angles=angles,labels=np.array(self.labels),
                  angle_columns=np.array(['palm_to_pad_deviation_from_down_deg','jaw_line_to_bar_deg']),
                  physics_hz=self.env.sim_freq,control_hz=self.env.control_freq)
