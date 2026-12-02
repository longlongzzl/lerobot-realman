"""Clean pull and release/HOME objectives. No modification of the policy actions."""
import json
import gymnasium as gym
import numpy as np
import torch
from physical import Physical, ROOT
from grasp_timing import arm_to_handle, approach_progress, closing_readiness, premature_close_cost, retreat_adjustment
from scene import root_pose, pose_delta


class DrawerCurriculum(gym.Wrapper):
    def __init__(self,env,*,practice_home=False):
        super().__init__(env)
        self.b=env.unwrapped
        self.training=self.b.num_envs==128
        assert self.training or self.b.num_envs==32
        self.rng=np.random.default_rng(714302)
        self.p=None
        self.resets=0
        self.kind=0
        # In each 20 resets, keep 12 natural starts and share the two open-drawer
        # starts between practicing release and practicing the return from clear.
        self.practice_home=practice_home
        self.schedule=(0,3,0,1,0,2,0,3,0,0)
        if practice_home:
            self.schedule+=(0,3,0,1,0,4,0,3,0,0)
        self.qualified=np.array(json.loads((ROOT/'bank_all_qualified.json').read_text())['qualified_indices'])

    def arm_distance(self):
        wrist=self.b.agent.robot.links_map['gripper_base_link'].pose.to_transformation_matrix()
        return arm_to_handle(wrist,self.original_handle)

    def select_start(self):
        kind=self.schedule[self.resets%len(self.schedule)] if self.training else 0
        if not kind:
            return kind,None
        ids=self.qualified
        groups=self.p.bank['group'].cpu().numpy()
        sources=self.p.bank['source_bank_pick'].cpu().numpy()
        pool=ids[(groups[ids]==kind)&~np.isin(sources[ids],[54,66])]
        return kind,self.rng.choice(pool,self.b.num_envs)

    def observe_home(self,obs):
        # Same seven actor inputs, expressed relative to the goal used by reward.
        obs['extra']['dist_to_rest_qpos']=self.b.agent.robot.qpos[:,:7]-self.b._return_qpos

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        b=self.b
        if self.p is None or self.p.g is not b.agent.controller.controllers['gripper']:
            self.p=Physical(self.env)
        p=self.p
        self.kind,picks=self.select_start()
        self.resets+=1
        if picks is not None:
            p.restore(picks)
            info=b.get_info()
            obs=b.get_obs(info)
            for index,camera in enumerate(obs['sensor_data'].values()):
                for name in ('mask','org_rgb'):
                    if name in camera:
                        info[f'{name}_{index}']=camera[name]
                for name,box in camera.get('roi_bboxes',{}).items():
                    info[f'roi_bbox_{index}_{name}']=box
        p.absolute.fill_(True)
        if self.practice_home:
            self.observe_home(obs)
        self.origin=root_pose(p)
        self.original_handle=b._get_handle_query_pos().clone()
        self.best_approach_distance=self.arm_distance()
        self.previous_arm_distance=self.best_approach_distance.clone()
        self.prev_ext=b._drawer_extension().clone()
        self.prev_error=(b.agent.robot.qpos[:,:7]-b._return_qpos).abs().mean(1)
        self.bad=torch.zeros_like(self.prev_ext,dtype=torch.bool)
        self.outside=self.bad.clone()
        info['workspace_failure']=self.outside.clone()
        assert 'mask_0' in info and all(f'roi_bbox_0_{key}' in info for key in ('handle','gripper'))
        self.previous_grasp=info['handle_grasped'].clone()
        self.grasp=self.bad.clone()
        self.acquired=self.bad.clone()
        self.clean_open=self.bad.clone()
        self.opened=((self.prev_ext>=.06)&info['handle_grasped']) if self.kind==2 else self.bad.clone()
        self.home_start=self.bad.clone()
        if self.kind==4:
            m=p.metrics()
            self.home_start=((m['ext']>=.06)&(~info['handle_grasped'])&(m['gap']>=.080)&
                             (m['dist']>=.06)&(m['force']<.5)&(m['clear']>=.01)&
                             (m['error']>.15)&~info['forbidden_contact_once']&~m['contact'])
            self.opened |= self.home_start
        self.released=self.home_start.clone()
        self.home=self.bad.clone()
        self.clean_hold=torch.zeros_like(self.prev_ext,dtype=torch.long)
        self.home_hold=self.clean_hold.clone()
        self.peak_base=self.prev_ext*0
        self.frames=[]
        self.distance_before=info['pad_mid_to_handle_dist'].clone()
        if not self.training:
            self.closest_pad_distance=self.distance_before.clone()
            self.saw_ready=self.bad.clone()
        self.far_frames=torch.zeros_like(self.clean_hold)
        self.far_full_close=torch.zeros_like(self.clean_hold)
        self.first_close_distance=torch.full_like(self.prev_ext,float('nan'))
        self.grip_trace=[]
        self.elapsed=0
        return obs,info

    def step(self,a):
        b,p=self.b,self.p
        ready=closing_readiness(b.agent.finger1_pad.pose.p,b.agent.finger2_pad.pose.p,
                                b._get_handle_query_pos(),b.handle_link.pose.to_transformation_matrix()[:,:3,0],
                                b.agent.robot.links_map['gripper_base_link'].pose.p)
        approach_before=~self.opened & ~self.previous_grasp
        eligible=approach_before & ~self.outside
        far=eligible & (self.distance_before>=.04)
        self.far_frames+=far.long()
        self.far_full_close+=(far & (a[:,-1]>=1)).long()
        wants_narrow=.455*(1+a[:,-1].clamp(-1,1))>.735
        first=eligible & wants_narrow & self.first_close_distance.isnan()
        self.first_close_distance=torch.where(first,self.distance_before,self.first_close_distance)
        obs,_,terminated,truncated,info=self.env.step(a)
        if self.practice_home:
            self.observe_home(obs)
        self.elapsed+=1
        m=p.metrics()
        ext,gap,grasp=m['ext'],m['gap'],info['handle_grasped']
        pose=root_pose(p)
        base,angle=pose_delta(pose,self.origin)
        self.peak_base=torch.maximum(self.peak_base,base)
        self.bad |= info['forbidden_contact_once']|(base>.010)|(angle>np.deg2rad(3))|((pose[:,2]-self.origin[:,2])>.005)
        outside=(base>.10)|(angle>np.deg2rad(20))
        crossed=outside & ~self.outside
        self.outside |= outside
        clean=~self.bad
        real_grasp=grasp & clean
        self.grasp |= grasp
        new_grasp=real_grasp & ~self.acquired
        self.acquired |= real_grasp
        self.clean_hold=torch.where(real_grasp&(ext>=.060),self.clean_hold+1,0)
        first_open=(self.clean_hold>=3)&~self.opened
        self.clean_open |= self.clean_hold>=3
        was_open=self.opened.clone()
        self.opened |= first_open
        release=(~grasp)&(m['force']<.5)&(gap>=.025)&(m['dist']>=.06)&(ext>=.06)
        new_release=self.opened & clean & release & ~self.released
        self.released |= new_release
        steady=(self.released&clean&release&(gap>=.080)&(m['error']<=.15)&(m['speed']<=.25)&
                (m['clear']>=.01)&(b._drawer_velocity().abs()<=.025))
        self.home_hold=torch.where(steady,self.home_hold+1,0)
        new_home=(self.home_hold>=10)&~self.home
        self.home |= new_home
        distance=self.arm_distance()
        approaching=approach_before & clean & ~grasp
        retreat=retreat_adjustment(self.best_approach_distance,self.previous_arm_distance,
                                  distance,approaching & ~self.acquired)
        self.best_approach_distance,pre=approach_progress(self.best_approach_distance,distance,approaching)
        pre=pre+retreat
        self.previous_arm_distance=distance
        pull=55*(ext-self.prev_ext).clamp(-.02,.02)+.040
        front=torch.where(grasp,pull,pre)+1.5*new_grasp+5.*first_open
        front=torch.where(clean,front,0.)
        clearance=(m['dist']/.060).clamp(0,1)
        release_reward=.045*(gap/.080).clamp(0,1)+.045*clearance
        error_progress=(self.prev_error-m['mean']).clamp(-.08,.08)
        home_reward=(12*error_progress-.08*m['mean']+.055*(gap/.080).clamp(0,1)
                     -.015*m['speed'].clamp(max=3)+.12*steady+4.*new_home)
        tail=torch.where(self.released,home_reward,release_reward)+2.*new_release
        reward=torch.where(was_open&clean,tail,front)
        timing_cost=premature_close_cost(ready,a[...,-1],gap) * (approach_before & ~grasp)
        reward-=timing_cost
        info.update(close_readiness_before_action=ready,premature_close_cost=timing_cost,
                    approach_progress_reward=pre,retreat_adjustment=retreat)
        self.previous_grasp=grasp.clone()
        if not self.training:
            self.grip_trace.append(torch.stack([self.distance_before,a[:,-1],gap,ready,grasp.float()],dim=1))
            self.closest_pad_distance=torch.minimum(self.closest_pad_distance,m['dist'])
            self.saw_ready |= (ready>=.5) & approach_before & clean
        self.distance_before=m['dist'].clone()
        reward-=.45*info['forbidden_contact'].float()+.08*((base-.004)/.01).clamp(0,3)
        reward-=.02*((m['force']-12)/10).clamp(0,4)
        reward=torch.where(self.outside,-2.*crossed.float(),reward)
        info['workspace_failure']=self.outside.clone()
        self.prev_ext=ext.clone()
        self.prev_error=m['mean']
        info.update(success=self.home_hold>=10,success_once=self.home.clone(),
                    clean_acquired=self.acquired.clone(),clean_pull=self.clean_open.clone(),
                    clean_release=self.released & ~self.home_start)
        if not self.training and self.elapsed%4==0:
            camera=next(iter(obs['sensor_data'].values()))
            self.frames.append(camera['rgb'][...,:3].byte().cpu().numpy().copy())
        if self.elapsed==320:
            counts={k:int(v.sum()) for k,v in dict(any_grasp=self.grasp,clean_grasp=self.acquired,clean_open=self.clean_open,
                        released=self.released & ~self.home_start,home=self.home,home_start=self.home_start,
                        outside=self.outside,forbidden=b._strict_episode_contacts.any(0)).items()}
            file='rollouts.jsonl' if self.training else 'natural_eval.jsonl'
            row=dict(episode_batch=self.resets,group=self.kind,n=b.num_envs,max_base_mm=float(self.peak_base.max()*1000),**counts)
            first=self.first_close_distance[torch.isfinite(self.first_close_distance)]
            row.update(first_narrow_command_count=first.numel(),
                       first_narrow_command_distance_median_mm=float(first.median()*1000) if first.numel() else None,
                       before_grasp_beyond_4cm_frames=int(self.far_frames.sum()),
                       full_close_beyond_4cm_frames=int(self.far_full_close.sum()))
            if not self.training and self.frames:
                import imageio.v2 as imageio
                row.update(closest_pad_median_mm=float(torch.quantile(self.closest_pad_distance,.5)*1000),
                           within_30mm=int((self.closest_pad_distance<=.030).sum()),
                           ready_to_close=int(self.saw_ready.sum()))
                ranking=100*self.home.float()+10*self.clean_open.float()+self.acquired.float()
                lane=int(ranking.argmax())
                row.update(video_lane=lane,video_clean_open=bool(self.clean_open[lane]),video_home=bool(self.home[lane]))
                row['video']=f'natural_{self.resets:04d}_lane{lane}.mp4'
                np.savez_compressed(ROOT/f'natural_{self.resets:04d}_grip.npz',
                                    trace=torch.stack(self.grip_trace).detach().cpu().numpy(),
                                    columns=['pre_distance_m','raw_grip_command','post_gap_m','pre_readiness','post_grasp'])
                imageio.mimwrite(ROOT/row['video'],[frame[lane] for frame in self.frames],fps=5,
                                 codec='libx264',ffmpeg_params=['-threads','1'])
            with (ROOT/file).open('a') as f:f.write(json.dumps(row)+'\n')
        return obs,reward, self.home_hold>=10,truncated,info

