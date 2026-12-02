import hashlib
import json
import os
import random

import numpy as np
import torch

from ab_observer import Observer as ResumeObserver
from segment_reward import effective_distance


def reset_replay(vec):
    random.seed(1922001)
    np.random.seed(1922001)
    torch.manual_seed(1922001)
    torch.cuda.manual_seed_all(1922001)
    return vec.reset(seed=223011)


def ready(env, info):
    axis,_ = env._pen_long_axis_world()
    dist = effective_distance(env.agent.tcp_pos-info['grasp_target'],axis,.0025)
    return (dist<=.005)&(info['approach_down_score']>=.95)&(info['tcp_jaw_to_pen_perp_score']>=.90)&~info['is_grasped']


class Observer(ResumeObserver):
    @torch.no_grad()
    def start(self,agent,opt,envs,eval_envs):
        super().start(agent,opt,envs,eval_envs)
        self.starts=(161,177)
        cfg=self.cfg
        with np.load(cfg['recording']) as source:
            self.actions=torch.as_tensor(source['original_mean'],device=self.train.device)
            self.initial_rgb=source['original_initial_rgb'][:2].copy()
            before=source['original_tcp']
        obs,info=reset_replay(eval_envs)
        assert np.array_equal(obs['rgb_0'][:2].cpu().numpy(),self.initial_rgb)
        env=eval_envs.unwrapped
        bank=[]
        probes=[]
        for t in range(max(self.starts)+1):
            if t in self.starts:
                i=self.starts.index(t)
                assert ready(env,info)[i] and torch.max(abs(env.agent.tcp_pos[i]-torch.as_tensor(before[t,i],device=env.device)))<.0001
                probes.append(__import__('oracle').same_frame_test(agent,env,obs,info,i))
                state=env.scene.get_sim_state()
                bank.append({g:{n:state[g][n][i].clone() for n in names} for g,names in [('actors',['pen','holder']),('articulations',['RM75'])]})
            if t<max(self.starts):
                obs,_,term,trunc,info=eval_envs.step(self.actions[t])
                assert not term.any() and not trunc.any()
        self.write('BEFORE.json',dict(scenes=probes))
        cls=type(env)
        native=cls._initialize_episode
        def initialize(u,ids,options):
            native(u,ids,options)
            if u is not self.train:
                return
            assert len(ids)==64
            rows=ids.long()%2
            state={g:{n:torch.stack([b[g][n] for b in bank])[rows] for n in elems} for g,elems in bank[0].items()}
            u.scene.set_sim_state(state,ids)
            u._pen_suspended_pose[ids]=u.pen.pose.raw_pose[ids]
            u._holder_reset_pose[ids]=u.holder.pose.raw_pose[ids]
        cls._initialize_episode=initialize
        obs,info=envs.reset(seed=26112501)
        assert ready(self.train,info).all(),ready(self.train,info)
        q=self.train.agent.robot.get_qpos()
        assert torch.isfinite(q).all()
        self.write('ALIGNED.json',dict(counts=[32,32],source_ticks=self.starts,sha256={
            str(i):hashlib.sha256(b['articulations']['RM75'].cpu().numpy().tobytes()).hexdigest() for i,b in enumerate(bank)},
            closure=info['gripper_closed_fraction'][:2].tolist()))
        # Both arms start sampling from the checkpoint's original RNG streams.
        c=torch.load(cfg['parent_checkpoint'],map_location='cpu',weights_only=False)
        rng=c['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state_all(rng['cuda'])
        return obs,info

    @torch.no_grad()
    def evaluate_node(self,step,agent):
        vec=self.eval_vector
        u=vec.unwrapped
        obs,info=reset_replay(vec)
        assert np.array_equal(obs['rgb_0'][:2].cpu().numpy(),self.initial_rgb)
        frames=[]
        trace=[]
        probes=[]
        agent.eval()
        for t in range(300):
            # The recorded prefix brings each lane to its original trigger.
            # After that, the learned policy commands all eight action channels.
            if t in self.starts:
                i=self.starts.index(t)
                probes.append(__import__('oracle').same_frame_test(agent,u,obs,info,i))
            act=self.actions[t].clone()
            if t>=self.starts[0]:
                pred=agent.get_action(obs,None,True)
                for i,start in enumerate(self.starts):
                    if t>=start:
                        act[i]=pred[i]
            if t>=self.starts[0]:
                force=torch.stack([u.scene.get_pairwise_contact_forces(k,u.pen).norm(dim=-1) for k in u.agent.robot.links]).amax(0)
                fields=dict(tcp=u.agent.tcp_pos,pen=u.pen.pose.raw_pose,closure=info['gripper_closed_fraction'],
                            command=(act[:,-1].clamp(-1,1)+1)/2,contact_force=force,held=info['is_grasped'],
                            clean=info['fit_acquisition_clean'],tip_z=info['pen_lower_tip'][:,-1],ready=ready(u,info),table=info['touching_table']|info['arm_touching_table'])
                trace.append({k:v[:2].cpu().numpy().copy() for k,v in fields.items()})
                if t%2==0:
                    frames.append(obs['rgb_0'][:2].cpu().numpy().copy())
            if t<299:
                obs,_,term,trunc,info=vec.step(act)
                assert not term.any() and not trunc.any()
        arrays={k:np.stack([r[k] for r in trace]) for k in trace[0]}
        np.savez_compressed(self.dir/('evaluation_'+str(step)+'.npz'),**arrays,frames=np.stack(frames),first_tick=self.starts[0],starts=self.starts)
        result=[]
        for i,start in enumerate(self.starts):
            at=start-self.starts[0]
            def get(k):return arrays[k][at:,i]
            contact=np.flatnonzero(get('contact_force')>.05)
            result.append(dict(clean_held_ticks=int((get('clean')&get('held')).sum()),tip_rise_mm=float(1000*(get('tip_z').max()-get('tip_z')[0])),end_held=bool(get('held')[-1]),start=start,initial_command=float(get('command')[0]),mean_closure20=float(get('closure')[1:21].mean()),
                               peak_closure=float(get('closure').max()),first_contact_after=int(contact[0]) if len(contact) else None,
                               max_force=float(get('contact_force').max()),held_ticks=int(get('held').sum()),ready_ticks=int(get('ready').sum()),
                               max_xy_mm=float(1000*np.linalg.norm(get('pen')[:,:2]-get('pen')[0,:2],axis=1).max()),table_ticks=int(get('table').sum())))
        self.write('EVAL_'+str(step)+'.json',dict(scenes=result,probes=probes))
        self.write('EVAL.json',dict(scenes=result,probes=probes,posttrigger_all_actions='learned',force_threshold_N=.05))
    def finish(self,agent,opt,eval_envs,args,get_infos,alpha):
        st=json.loads((self.dir/'PROGRESS.json').read_text())
        assert st['steps']==self.cfg['total_steps'] and (self.dir/'EVAL.json').exists()
        self.write('COMPLETED.json',dict(steps=st['steps'],updates=st['updates'],base_updates=self.base_updates,checkpoint_sha=hashlib.sha256((self.dir/'latest.pt').read_bytes()).hexdigest()))
        os._exit(0)
