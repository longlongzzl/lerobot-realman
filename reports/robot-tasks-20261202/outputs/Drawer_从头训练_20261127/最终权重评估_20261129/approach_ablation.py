"""Frozen-policy counterfactuals for the approach to the drawer handle."""
import json
import random
import time

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from curriculum import DrawerCurriculum
from drawer_ppo_impl_v24 import _bboxes_to_roi_mask
from physical import Agent, ENV, ROOT, get_infos, read
from scene import free_cabinet, root_pose


def infer(agent,obs,info,alpha):
    inputs=dict(obs)
    for name in ('gripper','handle'):
        inputs['roi_bbox_0_'+name]=info['roi_bbox_0_'+name]
    action=agent.get_action(inputs,get_infos(ENV,info),deterministic=True,alpha=alpha)
    encoder=agent.feature_net.extractors['rgb_0']
    h,w=obs['rgb_0'].shape[1:3]
    gold=_bboxes_to_roi_mask(encoder.last_gt_bboxes[:,1:2],h,w).bool()
    union=_bboxes_to_roi_mask(encoder.last_pred_bboxes,h,w).bool()
    area=gold.flatten(1).sum(1)
    coverage=(gold & union).flatten(1).sum(1)/area.clamp_min(1)
    return action,torch.where(area>0,coverage,float('nan'))


@torch.inference_mode()
def main():
    seed=741913
    free_cabinet(5.)
    base=gym.make(ENV,num_envs=32,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                  sim_backend='physx_cuda',render_mode='sensors',control_mode='pd_joint_target_delta_pos',
                  reconfiguration_freq=0,max_episode_steps=320,**read('env_config.json'))
    score=DrawerCurriculum(base)
    env=Flatten_Multi_RGBDObservationWrapper(score,rgb=True,depth=False,state=True)
    agents={}
    modes=[('current','current','current',1.),('v44','v44','v44',1.),
           ('current_gt','current','current',0.),('v44_gt','v44','v44',0.),
           ('current_arm_v44_jaw','current','v44',1.),('v44_arm_current_jaw','v44','current',1.)]
    report={}
    for tag,arm,jaw,alpha in modes:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        obs,info=env.reset(seed=seed,options={'reconfigure':True})
        b=score.b
        if not agents:
            for name in ('current','v44'):
                net=Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,
                          device=b.device,z_detach=False,private_dim=9,search_entropy=0.,act_type=1,
                          critic_use_pi=True,roi_keys=('gripper','handle')).to(b.device)
                net.load_state_dict(torch.load(ROOT/(name+'.pt'),map_location=b.device,weights_only=True))
                agents[name]=net.eval()
        score.p.absolute.fill_(jaw=='current')
        initial=torch.cat([root_pose(score.p),b.agent.robot.qpos,b.agent.robot.pose.raw_pose,
                           b.door.qpos,b._get_handle_query_pos()],1)
        if tag=='current':
            reference=initial.clone()
            reference_image=obs['rgb_0'].clone()
        pose_error=float((initial-reference).abs().max())
        assert pose_error<1.e-4,pose_error
        image_error=float((obs['rgb_0'].float()-reference_image.float()).abs().mean())
        frames=[]
        history=[]
        for step in range(160):
            action,coverage=infer(agents[arm],obs,info,alpha)
            if arm!=jaw:
                grip,_=infer(agents[jaw],obs,info,alpha)
                action=action.clone()
                action[:,-1]=grip[:,-1]
            obs,_,_,_,info=env.step(action)
            delta=b._pad_mid()-b._get_handle_query_pos()
            local=(b.handle_link.pose.to_transformation_matrix()[:,:3,:3].transpose(1,2)@delta[:,:,None]).squeeze(-1)
            history.append(torch.cat([local,b._finger_gap()[:,None],info['handle_grasped'][:,None],
                                        score.bad[:,None],coverage[:,None],action],1))
            if step%2==0 and tag in ('current','v44'):
                frames.append(obs['rgb_0'][0].byte().cpu().numpy())
        trace=torch.stack(history).cpu().numpy()
        np.savez_compressed(ROOT/(tag+'.npz'),trace=trace)
        dist=np.linalg.norm(trace[:,:,:3],axis=2)
        best=dist.min(0)
        held=trace[:,:,4]>0
        clean=trace[:,:,5]==0
        closest=trace[dist.argmin(0),np.arange(32),:3]
        report[tag]=dict(steps=160,seed=seed,n=32,max_initial_pose_error=pose_error,
                         mean_initial_rgb_error=image_error,grasp=int(held.any(0).sum()),
                         clean_grasp=int((held & clean).any(0).sum()),within30mm=int((best<=.030).sum()),
                         within15mm=int((best<=.015).sum()),closest_median_mm=float(np.median(best)*1000),
                         closest_local_xyz_mm=(1000*np.median(closest,axis=0)).tolist(),
                         initial_handle_roi_coverage=float(np.nanmedian(trace[0,:,6])),
                         tip_distance_at_1s_mm=float(1000*np.median(dist[19])))
        if frames:
            imageio.mimwrite(ROOT/(tag+'.mp4'),frames,fps=10,codec='libx264',ffmpeg_params=['-threads','1'])
        (ROOT/'approach.json').write_text(json.dumps(report,indent=2))
        with (ROOT/'health.jsonl').open('a') as f:
            f.write(json.dumps(dict(healthy=True,mode=tag,steps=32*160,time=time.time()))+'\n')
    env.close()


if __name__=='__main__':
    main()
