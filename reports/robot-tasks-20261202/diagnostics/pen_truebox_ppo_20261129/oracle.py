import torch
from mani_skill.utils.wrappers.flatten import Flatten_Multi_RGBDObservationWrapper

KEYS = ('gripper','object','holder')

def install():
    flatten=Flatten_Multi_RGBDObservationWrapper.observation
    def observation(wrapper,raw):
        camera=next(iter(raw['sensor_data'].values()))
        boxes=camera['roi_bboxes']
        result=flatten(wrapper,raw)
        for name in KEYS:
            box=boxes[name]
            assert box.shape==(len(result['rgb_0']),4)
            result['roi_bbox_0_'+name]=box.float()
        return result
    Flatten_Multi_RGBDObservationWrapper.observation=observation

def same_frame_test(agent,u,obs,info,i):
    from mani_skill.utils.structs.pose import Pose
    from segment_reward import effective_distance
    import random,numpy as np
    q=u.agent.robot.get_qpos().clone()
    pose=u.pen.pose.raw_pose.clone()
    axis,_=u._pen_long_axis_world()
    perpendicular=torch.stack([-axis[:,1],axis[:,0]],dim=1)
    perpendicular/=perpendicular.norm(dim=1,keepdim=True)
    rng=random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()
    rows=[]
    def restore():
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
    for mm in (0,-10,10,0):
        restore()
        moved=pose.clone();moved[i,:2]+=perpendicular[i]*mm*.001
        u.pen.set_pose(Pose.create_from_pq(p=moved[:,:3],q=moved[:,3:]))
        u.scene._gpu_apply_all();u.scene._gpu_fetch_all()
        inf=u.get_info();raw=u.get_obs(inf,unflattened=True)
        cam=next(iter(raw['sensor_data'].values()))
        x=dict(state=obs['state'],rgb_0=cam['rgb'])
        for k in KEYS:x['roi_bbox_0_'+k]=cam['roi_bboxes'][k].float()
        mu=agent.get_action(x,None,True)
        distance=effective_distance(u.agent.tcp_pos-inf['grasp_target'],axis,.0025)
        rows.append(dict(mm=mm,closure=float((mu[i,-1].clamp(-1,1)+1)/2),dist_mm=float(distance[i]*1000),box=x['roi_bbox_0_object'][i].tolist()))
        assert torch.equal(q,u.agent.robot.get_qpos())
    restore()
    return rows
