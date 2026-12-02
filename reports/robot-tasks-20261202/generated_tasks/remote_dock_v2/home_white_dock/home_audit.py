import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from home_layout import DOCK_XY,image_planes,margins
from stack_parent import DEFAULT_REST_QPOS
from camera_contract import project

def observe_reset(env,obs,index,split):
    n=env.num_envs
    read=lambda t:t.detach().cpu().numpy()
    home=np.array([np.pi/2,0,0,-np.pi/2,0,-np.pi/2,np.pi/3,0,0,0,0,0,0])
    np.testing.assert_allclose(DEFAULT_REST_QPOS,home,atol=2e-7,rtol=0)
    q=read(env.agent.robot.get_qpos())
    np.testing.assert_allclose(q,np.broadcast_to(home,q.shape),atol=2e-5,rtol=0)
    target=read(env.dock.pose.raw_pose)
    expected=[*DOCK_XY,0,2**-.5,0,0,2**-.5]
    np.testing.assert_allclose(target,np.broadcast_to(expected,target.shape),atol=2e-5,rtol=0)
    p=env.remote.pose.p
    rot=env.remote.pose.to_transformation_matrix()
    yaw=torch.atan2(rot[:,1,0],rot[:,0,0])
    scale=env.object_parameters['remote']['scale']
    ds=env.object_parameters['dock']['scale']
    gap,clear=margins(p[:,:2],yaw,scale,ds,p.new_tensor(image_planes()))
    assert float(gap.min())>=-1e-3 and float(clear.min())>=.0059
    sensor=obs['sensor_data']['base_camera']; params=obs['sensor_param']['base_camera']
    K=read(params['intrinsic_cv']);E=read(params['extrinsic_cv'])[:,:3,:]
    record={}
    seg=sensor['segmentation'][...,0]
    for name,position in [('remote',p),('dock',env.dock.pose.p+torch.stack((ds*0,ds*0,ds*.031),-1))]:
        pix,depth=project(K,E,read(position))
        assert np.min(depth)>0
        mask=read(torch.isin(seg,env._segmentation_ids_by_roi[name]))
        # Native labels and projection are independently derived. Check the centre projects
        # into the visible extent (allow silhouettes and occlusion of the physical centre).
        gaps=[]
        for m,(u,v) in zip(mask,pix):
            yy,xx=np.nonzero(m)
            assert len(xx)>0,(split,index,name)
            gaps.append(max(0,float(xx.min()-u),float(u-xx.max()),float(yy.min()-v),float(v-yy.max())))
        assert max(gaps)<12,(split,index,name,max(gaps))
        record[name]=round(max(gaps),4)
    if split=='train' and index in (0,3,7):
        rgb=read(sensor['rgb'][:3]); org=read(sensor['org_rgb'][:3])
        out=Path('camera_samples');out.mkdir(exist_ok=True)
        Image.fromarray(np.vstack((np.hstack(org),np.hstack(rgb)))).save(out/f'actor_{index}.png')
    return dict(lanes=n,home_max_error_rad=float(np.abs(q-home).max()),
                dock_max_pose_error=float(np.abs(target-expected).max()),reset_min_clearance_m=float(clear.min()),
                xy=read(p[:,:2]).tolist(),yaw_rad=read(yaw).tolist(),projection_outside_bbox_px=record)

def verify_distribution(rows):
    for split in ('train','eval'):
        records=[r['layout'][split] for r in rows]
        xy=np.concatenate([r['xy'] for r in records]);yaw=np.concatenate([r['yaw_rad'] for r in records])
        bins=np.histogram(yaw,bins=np.linspace(-np.pi,np.pi,13))[0]
        assert bins.min()>0 and np.all(np.ptp(xy,axis=0)>[.063,.050]),(split,bins,xy.min(0),xy.max(0))
    assert len({b for r in rows for b in r['bg_examples']})>8
    for name in ('remote','dock'):
        for key in ('roughness','specular','scale','friction','mass_multiplier','color'):
            if name=='dock' and key=='color':
                continue
            a=np.concatenate([np.asarray(r['object_parameters'][name][key]) for r in rows])
            assert np.ptp(a,axis=0).max()>.015,(name,key)
