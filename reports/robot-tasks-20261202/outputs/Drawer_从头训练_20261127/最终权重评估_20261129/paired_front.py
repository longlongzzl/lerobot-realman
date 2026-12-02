"""Replay three archived actors at the same free-cabinet natural starts."""
import json
import random
import time

import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from curriculum import DrawerCurriculum
from physical import Agent, ENV, ROOT, front_action, read
from scene import free_cabinet, root_pose


@torch.inference_mode()
def main():
    free_cabinet(5.)
    torch.manual_seed(714302)
    base = gym.make(ENV,num_envs=32,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                    sim_backend='physx_cuda',render_mode='sensors',control_mode='pd_joint_target_delta_pos',
                    reconfiguration_freq=1,max_episode_steps=320,**read('env_config.json'))
    score = DrawerCurriculum(base)
    env = Flatten_Multi_RGBDObservationWrapper(score,rgb=True,depth=False,state=True)
    results = {}
    for name in ('previous','record','v44'):
        seed = 741913
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        obs,info = env.reset(seed=seed,options={'reconfigure':True})
        b = score.b
        assert score.kind==0
        score.p.absolute.fill_(name!='v44')
        poses = torch.cat([root_pose(score.p),b.door.qpos,b.agent.robot.pose.raw_pose,
                           b.agent.robot.qpos,b._get_handle_query_pos()],dim=1).clone()
        if name=='previous':
            reference = poses
            rgb = obs['rgb_0'].clone()
        initial_image_error = float((obs['rgb_0'].float()-rgb.float()).abs().mean())
        agent = Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,
                      device=b.device,z_detach=False,private_dim=9,search_entropy=0.,
                      act_type=1,critic_use_pi=True,roi_keys=('gripper','handle')).to(b.device)
        agent.load_state_dict(torch.load(ROOT/(name+'.pt'),map_location=b.device,weights_only=True),strict=True)
        agent.eval()
        distances = [score.arm_distance().clone()]
        trace = []
        for _ in range(320):
            action = front_action(agent,obs,info)
            obs,_,_,_,info = env.step(action)
            distances.append(score.arm_distance().clone())
            trace.append(torch.stack([info['pad_mid_to_handle_dist'], b._finger_gap(),
                         info['handle_grasped'].float(),b._drawer_extension(),score.bad.float(),
                         info['forbidden_contact'].float()],dim=-1))
        values = torch.stack(trace)
        assert torch.isfinite(values).all()
        row = json.loads((ROOT/'natural_eval.jsonl').read_text().splitlines()[-1])
        row.update(max_initial_pose_diff=float((poses-reference).abs().max()),
                   initial_image_mean_abs_diff=initial_image_error,
                   grasped_and_opened=int(((values[:,:,2]>0)&(values[:,:,3]>=.06)).any(0).sum()),
                   cabinet_over_10mm=int((score.peak_base>.01).sum()))
        np.savez_compressed(ROOT/(name+'_trace.npz'),arm_distance=torch.stack(distances).cpu().numpy(),
                            trace=values.cpu().numpy(),poses=poses.cpu().numpy(),
                            columns=['pad_distance','gap','grasp','extension','bad','forbidden'])
        results[name] = row
        (ROOT/'paired.json').write_text(json.dumps(results,indent=2))
        with (ROOT/'health.jsonl').open('a') as f:
            f.write(json.dumps(dict(healthy=True,actor=name,controls=10240,time=time.time()))+'\n')
        print(name,row,flush=True)
    env.close()


if __name__=='__main__':
    main()
