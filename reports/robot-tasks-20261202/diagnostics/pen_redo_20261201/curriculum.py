"""Reset-only physical curriculum and a bounded PPO exploration experiment."""
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from ab_observer import Observer as Base
from ab_eval import evaluate

def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()

def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])

class Observer(Base):
    @torch.no_grad()
    def start(self, agent, opt, envs, eval_envs):
        super().start(agent, opt, envs, eval_envs)
        saved = rng_state()
        env = eval_envs.unwrapped
        source = np.load(self.cfg['recording'])
        random.seed(1922001)
        np.random.seed(1922001)
        torch.manual_seed(1922001)
        torch.cuda.manual_seed_all(1922001)
        obs, info = eval_envs.reset(seed=237022)
        assert np.array_equal(obs['rgb_0'].cpu().numpy(), source['initial_rgb'])
        steps = (60, 119, 174)
        bank = []
        examples = []
        for step in range(max(steps) + 1):
            if step in steps:
                err = (env.agent.tcp_pos - torch.as_tensor(source['tcp'][step], device=env.device)).norm(dim=-1)
                force = torch.stack([env.scene.get_pairwise_contact_forces(link, env.pen).norm(dim=-1) for link in env.agent.robot.links]).amax(0)
                assert err.max() < .0005 and not info['is_grasped'].any() and force.max() < .05
                assert not info['arm_touching_table'].any() and not info['self_coll'].any()
                state = env.scene.get_sim_state()
                group_names = {'actors':['pen','holder'], 'articulations':['RM75']}
                bank.append({g:{n:state[g][n].clone() for n in names} for g,names in group_names.items()})
                examples.append(dict(t=step,max_replay_error_mm=float(err.max()*1000),
                    closed=info['gripper_closed_fraction'].tolist(),distance_mm=(1000*info['grasp_target_dist']).tolist(),max_force=float(force.max())))
            if step < max(steps):
                obs, _, term, trunc, info = eval_envs.step(torch.as_tensor(source['action'][step], device=env.device))
                assert not term.any() and not trunc.any()
        # A single neutral initialization of two existing jaw parameters. No action
        # intervention or auxiliary learner runs on any actual training transition.
        bias = agent.actor_mean[-1].bias
        logstd = agent.actor_logstd
        before = [float(bias[-1]), float(logstd[0,-1].exp())]
        bias[-1].add_(1.05)
        logstd[0,-1] = math.log(.22)
        for param, index in [(bias,-1), (logstd,(0,-1))]:
            for slot in ('exp_avg','exp_avg_sq'):
                opt.state[param][slot][index] = 0.
        self.write('INIT.json', dict(source_seed=237022,examples=examples,jaw_before=before,
            jaw_after=[float(bias[-1]),float(logstd[0,-1].exp())],counts=[16,16,16,16]))
        cls = type(env)
        initialize_native = cls._initialize_episode
        state_bank = {g:{n:torch.cat([b[g][n] for b in bank]) for n in items} for g,items in bank[0].items()}
        def initialize(u, ids, options):
            initialize_native(u, ids, options)
            if u is not self.train:
                return
            assert len(ids)==64
            rng = u._ready_reset_rng
            order = torch.as_tensor(rng.permutation(64),device=u.device)
            natural, selected = ids[order[:16]], ids[order[16:]]
            rows = torch.as_tensor(np.concatenate([rng.permutation(16)+16*i for i in range(3)]),device=u.device)
            initial = u.scene.get_sim_state()
            expected = {g:{n:initial[g][n][natural].clone() for n in names} for g,names in state_bank.items()}
            u.scene.set_sim_state({g:{n:v[rows] for n,v in group.items()} for g,group in state_bank.items()},selected)
            actual = u.scene.get_sim_state()
            for g,items in expected.items():
                for n,values in items.items():
                    assert torch.equal(values,actual[g][n][natural])
            u._pen_suspended_pose[selected] = u.pen.pose.raw_pose[selected]
            u._holder_reset_pose[selected] = u.holder.pose.raw_pose[selected]
            q = u.agent.robot.get_qpos()
            for controller in u.agent.controller.controllers.values():
                indices = torch.as_tensor(controller.active_joint_indices,device=u.device).long().flatten()
                for attr in ('_target_qpos','_start_qpos'):
                    target = getattr(controller,attr,None)
                    if target is not None:
                        target[selected] = q.index_select(-1,indices)[selected]
            u._ready_reset_row[selected] = rows
        cls._initialize_episode = initialize
        restore_rng(saved)
        obs, info = envs.reset(seed=26120101)
        assert not info['is_grasped'].any()
        indexes = self.train._ready_reset_row
        assert int((indexes<0).sum())==16
        for control in self.train.agent.controller.controllers.values():
            buf=getattr(control,'_target_qpos',None)
            if buf is not None:
                assert torch.allclose(buf[indexes>=0], control.qpos[indexes>=0], atol=1e-5)
        self.stages = torch.zeros((4,6),device=self.train.device,dtype=torch.float64)
        self.evaluate_node(self.base_steps, agent)
        restore_rng(saved)
        return obs, info

    def train_tick(self,info):
        super().train_tick(info)
        if not hasattr(self,'stages'):
            return
        group = self.train._ready_reset_row
        stage = torch.where(group<0,0,1+group//16)
        for i in range(4):
            mask=stage==i
            c=info['gripper_closed_fraction']
            self.stages[i] += torch.stack([mask.sum(),(mask & info['ab_reward_ready']).sum(),
                (mask & info['is_grasped']).sum(),(mask & info['is_grasped'] & info['fit_acquisition_clean']).sum(),
                (mask & (c>.8)).sum(),(mask & info['is_grasped'] & (info['pen_lower_tip'][:,-1]>.025)).sum()])
    def epoch(self,it,step,updates,agent,opt):
        with (self.dir/'by_start.jsonl').open('a') as out:
            out.write(json.dumps(dict(steps=step,rows=self.stages.cpu().tolist()))+'\n')
        self.stages.zero_()
        super().epoch(it,step,updates,agent,opt)

    @torch.no_grad()
    def evaluate_node(self,step,agent):
        mode = agent.training
        state = rng_state()
        try:
            agent.eval()
            evaluate(self,agent,self.eval_vector,step)
        finally:
            restore_rng(state)
            agent.train(mode)

    def finish(self,agent,opt,eval_envs,args,get_infos,alpha):
        import os
        result=json.loads((self.dir/'PROGRESS.json').read_text())
        assert result['steps']==self.cfg['total_steps']
        assert all((self.dir/('eval_'+str(step)+'_26120111.npz')).exists() for step in [self.base_steps]+self.cfg['eval_steps'])
        self.write('COMPLETED.json',dict(**result,checkpoint_sha=hashlib.sha256((self.dir/'latest.pt').read_bytes()).hexdigest()))
        os._exit(0)
