"""Measure natural capture geometry and isolate loss of a real grasp at policy handoff."""
import json
import time
import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper
from curriculum import DrawerCurriculum
from grasp_timing import closing_readiness
from physical import Agent, ENV, ROOT, front_action, read
from scene import free_cabinet, root_pose, pose_delta


def measurements(b,info):
    left,right=b.agent.finger1_pad.pose.p,b.agent.finger2_pad.pose.p
    handle=b._get_handle_query_pos()
    matrix=b.handle_link.pose.to_transformation_matrix()
    offset=((left+right)/2-handle)
    local=(matrix[:,:3,:3].transpose(1,2)@offset.unsqueeze(-1)).squeeze(-1)
    axis=matrix[:,:3,0]
    ready=closing_readiness(left,right,handle,axis,b.agent.robot.links_map['gripper_base_link'].pose.p)
    return torch.cat([local,b._finger_gap()[:,None],ready[:,None],info['handle_grasped'].float()[:,None],
                      info['forbidden_contact'].float()[:,None]],1)


@torch.inference_mode()
def main():
    free_cabinet(5.)
    base=gym.make(ENV,num_envs=32,obs_mode='rgb+segmentation',reward_mode='normalized_dense',
                  sim_backend='physx_cuda',render_mode='sensors',control_mode='pd_joint_target_delta_pos',
                  reconfiguration_freq=1,max_episode_steps=320,**read('env_config.json'))
    score=DrawerCurriculum(base)
    env=Flatten_Multi_RGBDObservationWrapper(score,rgb=True,depth=False,state=True)
    obs,info=env.reset(seed=741913)
    b=score.b
    agent=Agent('softmax',2.,env,sample_obs=obs,net_type='4',choice=10,tcl_choice=1,device=b.device,
                z_detach=False,private_dim=9,search_entropy=0.,act_type=1,critic_use_pi=True,
                roi_keys=('gripper','handle')).to(b.device)
    agent.load_state_dict(torch.load(ROOT/'final.pt',map_location=b.device,weights_only=True),strict=True)
    agent.eval()
    def receipt(block):
        with (ROOT/'health.jsonl').open('a') as f:
            f.write(json.dumps(dict(healthy=True,block=block,time=time.time()))+'\n')
    trace=[]
    for _ in range(320):
        a=front_action(agent,obs,info)
        trace.append(torch.cat([measurements(b,info),a[:,-1:]],1))
        obs,_,_,_,info=env.step(a)
    np.savez_compressed(ROOT/'natural_capture.npz',trace=torch.stack(trace).cpu().numpy())
    receipt('natural')
    rows=[]
    ids=score.qualified
    groups=score.p.bank['group'].cpu().numpy()
    # Restore through the same native hand and 15 settling controls used in training.
    for kind in (1,3):
        pool=ids[groups[ids]==kind]
        for block,k in enumerate(range(0,len(pool),32)):
            chunk=pool[k:k+32]
            picks=np.resize(chunk,32)
            modes=('policy','retain_jaw','retain_arm','retain_both') if kind==1 else ('initial',)
            initial_reference=None
            for mode in modes:
                env.reset(seed=741950+block)
                p=score.p
                p.restore(picks)
                p.absolute.fill_(True)
                info=b.get_info()
                raw_obs=b.get_obs(info)
                for index,camera in enumerate(raw_obs['sensor_data'].values()):
                    for name,box in camera.get('roi_bboxes',{}).items():
                        info[f'roi_bbox_{index}_{name}']=box
                obs=env.observation(raw_obs)
                start=measurements(b,info)
                position=torch.cat([b.agent.robot.qpos,b.door.qpos,root_pose(p)],dim=1)
                if initial_reference is None:
                    initial_reference=position.clone()
                start_diff=(position-initial_reference).abs().amax(1)
                history=[start]
                actions=[]
                clean=[]
                origin=root_pose(p)
                # Only these diagnostics substitute one action component.
                for _ in range(32 if kind==1 else 0):
                    a=front_action(agent,obs,info).clone()
                    if mode in ('retain_arm','retain_both'):
                        a[:,:7]=0
                    if mode in ('retain_jaw','retain_both'):
                        a[:,-1]=p.bank['gripper_drive_target'][picks].reshape(-1)/.455-1
                    actions.append(a.clone())
                    obs,_,_,_,info=env.step(a)
                    history.append(measurements(b,info))
                    pos=root_pose(p)
                    shift,tilt=pose_delta(pos,origin)
                    clean.append(~info['forbidden_contact_once'] & (shift<=.01) &
                                 (tilt<=np.deg2rad(3)) & ((pos[:,2]-origin[:,2])<=.005))
                hist=torch.stack(history).cpu().numpy()
                for i,pick in enumerate(chunk):
                    row=dict(kind=kind,pick=int(pick),mode=mode,initial=hist[0,i].tolist(),
                             matched_error=float(start_diff[i]))
                    if kind==1:
                        held=hist[1:,i,5]>0
                        row.update(held=held.tolist(),clean=torch.stack(clean)[:,i].cpu().tolist(),
                                   jaw_target=float(.455*(1+actions[0][i,-1].clamp(-1,1))),
                                   gap_after_mm=(hist[1:6,i,3]*1000).tolist())
                    rows.append(row)
            (ROOT/'grasp_probe.json').write_text(json.dumps(rows))
            receipt(f'group{kind}_{block}')
    env.close()


if __name__=='__main__':
    main()
