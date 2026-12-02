"""Train Ours on the new asset with its measured handle geometry."""
import json
import imageio.v2 as imageio
import torch
import h3c_env
import fresh
import grasp_only
from physical import ROOT, read
from rounded_reward import TaskScore
from scene import pose_delta, root_pose


def geometry(b):
    center=b._get_handle_query_pos()
    left,right=b.agent.finger1_pad.pose.p,b.agent.finger2_pad.pose.p
    rot=b.handle_link.pose.to_transformation_matrix()[:,:3,:3]
    axis=rot[:,:,0]
    mid=(left+right)/2
    # Credit the middle 80 mm of the 90 mm straight section. Keep 5 mm before each bend.
    along=((mid-center)*axis).sum(1).clamp(-.040,.040)
    offset=mid-center-along[:,None]*axis
    ready=grasp_only.closing_readiness(left,right,center+along[:,None]*axis,axis,
                                      b.agent.robot.links_map['gripper_base_link'].pose.p)
    return offset.norm(dim=1),(offset*rot[:,:,2]).sum(1),ready


def shape_terms(gap,distance):
    near=((.200-distance)/.100).clamp(0,1)
    insertion=((.025-distance)/.020).clamp(0,1)
    desired=.048-(.048-CLOSED_GAP)*insertion
    aperture=1-torch.tanh(25*(gap-desired).abs())
    return dict(reach=2*(1-torch.tanh(12*distance))*(.15+.85*aperture),
                aperture_reward=.50*aperture*near)


class RoundedDrawer(grasp_only.StableGrasp):
    def __init__(self, env):
        super().__init__(env)
        self.schedule = (0,3,1,3,2,3) if self.practice.get('opened_held') else (0,3,1,3,1,3)

    def select_start(self):
        if self.training and self.schedule[self.resets % len(self.schedule)]==2:
            return 2,self.rng.choice(self.practice['opened_held'],self.b.num_envs)
        return super().select_start()

    def reset(self, **kwargs):
        obs,info = super().reset(**kwargs)
        self.horizon = {0:480,3:64,1:192,2:96}[self.kind]
        extension = self.b._drawer_extension()
        open_start = (self.kind==2) & self.initial_held & (extension>=.060) & ~self.bad
        self.score = TaskScore(self.before[0],extension,self.initial_held,open_start,
                               self.practice['measured_hold_gap_m'])
        return obs,info

    def step(self, action):
        outside_before = self.outside.clone()
        obs,_,terminated,truncated,info = super().step(action)
        distance,_,ready = self.before
        shift,_ = pose_delta(root_pose(self.p),self.origin)
        reward,success = self.score.advance(
            distance,ready,self.b._finger_gap(),info['handle_grasped'],self.b._drawer_extension(),
            self.b._peak_handle_force,~self.bad,info['forbidden_contact'],
            shift,self.outside,self.outside & ~outside_before)
        info.update(success=success,success_once=self.score.completed.clone())
        if self.elapsed==self.horizon:
            row=dict(batch=self.resets,group=self.kind,n=self.b.num_envs,
                     clean_contact=int(self.ever_held.sum()),clean_hold_1s=int((self.longest>=20).sum()),
                     opened=int(self.score.opened.sum()),withdrawn=int(self.score.completed.sum()),
                     withdrawn_at_end=int(success.sum()))
            if not self.training:
                rank=(4*self.score.completed.long()+2*self.score.opened.long()+
                      (self.longest>=20).long()).float() + self.longest.clamp(max=20)/100.
                lane=int(rank.argmax())
                row['video']=f'rounded_natural_{self.resets:04d}_lane{lane}.mp4'
                imageio.mimwrite(ROOT/row['video'],[frame[lane] for frame in self.frames],
                                 fps=5,codec='libx264',ffmpeg_params=['-threads','1'])
                self.keep_evaluated_model(row)
            with (ROOT/('task_train.jsonl' if self.training else 'task_eval.jsonl')).open('a') as f:
                f.write(json.dumps(row)+'\n')
        elif self.training and self.kind and self.elapsed==1:
            held=self.initial_held
            post=info['handle_grasped']
            row=dict(batch=self.resets,group=self.kind,n=self.b.num_envs,initial_held=int(held.sum()),
                     lost_contact=int((held & ~post).sum()),retained_clean=int((held & post & ~self.bad).sum()),
                     forbidden=int(info['forbidden_contact'].sum()),median_grip_command=float(action[:,-1].median()))
            with (ROOT/'practice_first_control.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
        return obs,reward,terminated,truncated,info

    def keep_evaluated_model(self,row):
        for name,keys in [('grasp',('clean_hold_1s','clean_contact')),('task',('withdrawn','opened'))]:
            score=tuple(row[k] for k in keys)
            note=ROOT/f'best_natural_{name}.json'
            previous=tuple(json.loads(note.read_text())['score']) if note.exists() else (0,0)
            if score<=previous:
                continue
            path=ROOT/f'best_natural_{name}.pt'
            temp=path.with_suffix('.tmp')
            torch.save(RoundedDrawer.evaluated_actor.state_dict(),temp)
            temp.replace(path)
            note.write_text(json.dumps(dict(score=score,checkpoint=path.name,**row),indent=2))


if __name__=='__main__':
    CLOSED_GAP=read('grasp_practice.json')['measured_hold_gap_m']
    grasp_only.geometry=geometry
    grasp_only.grasp_state_terms=shape_terms
    grasp_only.StableGrasp=RoundedDrawer
    initialize=fresh.init_audit
    def capture_evaluated_actor(agent):
        initialize(agent)
        RoundedDrawer.evaluated_actor=agent
    fresh.init_audit=capture_evaluated_actor
    fresh.main()
