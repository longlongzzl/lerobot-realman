"""Exercise the actual curriculum reset and return score in the free-cabinet simulator."""
import json
import time
import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from curriculum import DrawerCurriculum
from physical import Agent, ENV, ROOT, front_action, read
from scene import free_cabinet, root_pose


class AuditStarts(DrawerCurriculum):
    picks = None

    def select_start(self):
        if self.picks is None:
            return super().select_start()
        return 4,self.picks

    def observe_home(self,obs):
        self.original_error = obs['extra']['dist_to_rest_qpos'].clone()
        super().observe_home(obs)
        self.new_error = obs['extra']['dist_to_rest_qpos'].clone()


@torch.inference_mode()
def main():
    free_cabinet(5.)
    base = gym.make(ENV,num_envs=32,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                    sim_backend='physx_cuda',render_mode='sensors',control_mode='pd_joint_target_delta_pos',
                    reconfiguration_freq=1,max_episode_steps=320,**read('env_config.json'))
    score = AuditStarts(base,practice_home=True)
    env = Flatten_Multi_RGBDObservationWrapper(score,rgb=True,depth=False,state=True)
    obs,_ = env.reset(seed=741913)
    assert score.kind==0 and not score.released.any() and not score.opened.any()
    agent = Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,
                  device=score.b.device,z_detach=False,private_dim=9,search_entropy=0.,
                  act_type=1,critic_use_pi=True,roi_keys=('gripper','handle')).to(score.b.device)
    agent.load_state_dict(torch.load(ROOT/'final.pt',map_location=score.b.device,weights_only=True),strict=True)
    agent.eval()
    ids = score.qualified
    ids = ids[score.p.bank['group'][ids].cpu().numpy()==4]
    rows = []
    for block,start in enumerate(range(0,len(ids),32)):
        picks = ids[start:start+32]
        score.picks = np.resize(picks,32)
        for mode in ('hold','joint_reference','policy'):
            obs,info = env.reset(seed=741913+block,options={'reconfigure':True})
            p,b = score.p,score.b
            target = b._return_qpos
            torch.testing.assert_close(target,p.bank['home_qpos'][score.picks],rtol=0,atol=0)
            q = b.agent.robot.qpos[:,:7]
            old_error = (score.original_error - (q-target)).abs().amax(1)
            torch.testing.assert_close(score.new_error,q-target)
            assert not score.home.any() and not score.acquired.any() and not score.clean_open.any()
            initial = torch.cat([q,root_pose(p),b._drawer_extension()[:,None]],1).clone()
            if mode=='hold':
                reference = initial
            start_diff = (initial-reference).abs().amax(1)
            initial_error = (q-target).abs().clone()
            possible = score.home_start.clone()
            alive = torch.ones_like(possible)
            total = torch.zeros_like(old_error)
            first = torch.full_like(old_error,-1)
            at_end = initial_error.clone()
            for t in range(160):
                if mode=='policy':
                    action = front_action(agent,obs,info)
                else:
                    action = torch.zeros((32,8),device=b.device)
                    action[:,-1] = -1.
                    if mode=='joint_reference':
                        delta = target-p.arm._target_qpos
                        action[:,:7] = delta.clamp(-.008,.008)/.05
                obs,reward,done,_,info = env.step(action)
                torch.testing.assert_close(score.new_error,b.agent.robot.qpos[:,:7]-target)
                assert torch.isfinite(reward).all()
                total += (.99**t)*reward*alive
                at_end = torch.where(alive[:,None],score.new_error.abs(),at_end)
                first = torch.where(alive & done,t+1,first)
                alive &= ~done
            for i,pick in enumerate(picks):
                rows.append(dict(pick=int(pick),source=int(p.bank['source_bank_pick'][pick]),mode=mode,
                                 valid=bool(possible[i]),initial=initial_error[i].tolist(),end=at_end[i].tolist(),
                                 old_obs_offset_rad=float(old_error[i]),matched_start_max_delta=float(start_diff[i]),
                                 success_step=int(first[i]),discounted_return=float(total[i])))
            (ROOT/'home_audit.json').write_text(json.dumps(rows))
            with (ROOT/'health.jsonl').open('a') as f:
                f.write(json.dumps(dict(healthy=True,block=block,mode=mode,controls=32*160,time=time.time()))+'\n')
            print('HOME AUDIT',block,mode,'valid',int(possible[:len(picks)].sum()),
                  'completed',int(((first[:len(picks)]>0)&possible[:len(picks)]).sum()),flush=True)
    env.close()


if __name__=='__main__':
    main()
