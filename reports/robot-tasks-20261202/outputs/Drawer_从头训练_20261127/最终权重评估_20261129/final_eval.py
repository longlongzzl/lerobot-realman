"""Frozen rollouts from fully closed natural starts in the training simulator."""
import json
import time
import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from physical import Agent, ENV, ROOT, front_action, read
from curriculum import DrawerCurriculum
from scene import free_cabinet


@torch.no_grad()
def main():
    free_cabinet(5.)
    audit=json.loads((ROOT/'RUN_CONTRACT.json').read_text()).get('motion_audit',False)
    torch.manual_seed(714302)
    cfg=read('env_config.json')
    base=gym.make(ENV,num_envs=32,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                  sim_backend='physx_cuda',render_mode='sensors',control_mode='pd_joint_target_delta_pos',
                  reconfiguration_freq=1,max_episode_steps=320,**cfg)
    score=DrawerCurriculum(base)
    env=Flatten_Multi_RGBDObservationWrapper(score,rgb=True,depth=False,state=True)
    agent=None
    results=[]
    for seed in (741913,741914,741915):
        obs,info=env.reset(seed=seed)
        assert score.kind==0 and score.p.absolute.all()
        if agent is None:
            agent=Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,
                        device=torch.device('cuda'),z_detach=False,private_dim=9,search_entropy=0.,
                        act_type=1,critic_use_pi=True,roi_keys=('gripper','handle')).cuda()
            agent.load_state_dict(torch.load(ROOT/'final.pt',map_location='cpu',weights_only=True),strict=True)
            agent.requires_grad_(False).eval()
        start=info['pad_mid_to_handle_dist'].clone()
        closest=start.clone()
        trace=[]
        motion=[]
        robot=score.b.agent.robot
        wrist=robot.links_map['gripper_base_link']
        for step in range(320):
            a=front_action(agent,obs,info)
            distance_before=info['pad_mid_to_handle_dist'].clone()
            gap_before=score.b._finger_gap().clone()
            grasp_before=info['handle_grasped'].clone()
            obs,reward,_,_,info=env.step(a)
            if audit:
                midpoint=(score.b.agent.finger1_pad.pose.p+score.b.agent.finger2_pad.pose.p)/2
                motion.append(torch.cat([wrist.pose.p,midpoint,score.b._get_handle_query_pos(),
                                         robot.qpos[:,:7],reward[:,None],score.arm_distance()[:,None],
                                         info['premature_close_cost'][:,None]],dim=1))
            gap_after=score.b._finger_gap()
            trace.append(torch.stack([distance_before, gap_before, a[:,-1], gap_after, grasp_before.float(),
                                      info['handle_grasped'].float(), info['forbidden_contact'].float()],dim=-1))
            closest=torch.minimum(closest,info['pad_mid_to_handle_dist'])
        assert torch.isfinite(closest).all()
        row=json.loads((ROOT/'natural_eval.jsonl').read_text().splitlines()[-1])
        history=torch.stack(trace)
        if audit:
            values=torch.stack(motion).cpu().numpy()
            np.savez_compressed(ROOT/f'motion_{seed}.npz',wrist=values[:,:,:3],pad=values[:,:,3:6],
                                handle=values[:,:,6:9],qpos=values[:,:,9:16],reward=values[:,:,16],
                                arm_distance=values[:,:,17],closing_cost=values[:,:,18])
        early=(history[:,:,0]>=.04)&(history[:,:,4]==0)
        full_close=history[:,:,2]>=1
        too_narrow=history[:,:,3]<.030
        np.savez_compressed(ROOT/f'grip_trace_{seed}.npz',trace=history.cpu().numpy(),
                            columns=['pre_distance_m','pre_gap_m','raw_command','post_gap_m','pre_grasp',
                                     'post_grasp','forbidden_contact'])
        row.update(seed=seed,start_mm=(start*1000).tolist(),min_mm=(closest*1000).tolist(),
                   pregrasp_beyond_4cm_frames=int(early.sum()),
                   full_close_beyond_4cm_frames=int((full_close&early).sum()),
                   gap_below_30mm_beyond_4cm_frames=int((too_narrow&early).sum()))
        results.append(row)
        (ROOT/'final_results.json').write_text(json.dumps(results,indent=2))
        with (ROOT/'health.jsonl').open('a') as f:
            f.write(json.dumps(dict(healthy=True,seed=seed,controls=32*320,measurement='finite physically simulated evaluation',at=time.time()))+'\n')
        print('FINAL EVAL',seed,row['any_grasp'],row['clean_open'],flush=True)
    env.close()


if __name__=='__main__':
    main()

