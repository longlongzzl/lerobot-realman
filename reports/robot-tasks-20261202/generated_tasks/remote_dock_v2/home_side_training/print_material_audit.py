"""Read materials and geometry from native components and compare paired actual camera frames."""
from pathlib import Path
from unittest.mock import patch
import random
import numpy as np
from PIL import Image
import torch
from sapien.physx import PhysxRigidDynamicComponent
from sapien.render import RenderBodyComponent
import paper_dock_env
from print_material import BLACK, WHITE, dock_colors

def read(tensor):
    return tensor.detach().cpu().numpy()

def geometry(env):
    params=env.object_parameters
    albedo=read(params['dock']['color'])
    families=np.where(albedo[:,0]<.5,'black','white')
    assert np.array_equal(albedo[:,0],albedo[:,1]) and np.array_equal(albedo[:,0],albedo[:,2])
    allowed=((albedo[:,0]>=BLACK[0]-1e-6)&(albedo[:,0]<=BLACK[1]+1e-6))|((albedo[:,0]>=WHITE[0]-1e-6)&(albedo[:,0]<=WHITE[1]+1e-6))
    assert np.all(allowed) and np.all(albedo[:,3]==1)
    r,d=(read(params[n]['scale']) for n in ('remote','dock'))
    assert min(r.min(),d.min())>=.9-1e-6 and max(r.max(),d.max())<=1.1+1e-6
    clear=np.column_stack((35*d-29.2*r,52*d-42*r))
    assert clear.min()>=4.-1e-4
    count=0
    for n,scales in [('dock',d),('remote',r)]:
        for i,item in enumerate(getattr(env,n)._objs):
            entity=getattr(item,'entity',item)
            body=entity.find_component_by_type(PhysxRigidDynamicComponent)
            shapes=body.get_collision_shapes()
            assert len(shapes)==(14 if n=='dock' else 19)
            for shape in shapes:
                np.testing.assert_allclose(shape.scale,scales[i],rtol=0,atol=2e-6)
            rend=entity.find_component_by_type(RenderBodyComponent)
            assert rend.render_shapes
            for shape in rend.render_shapes:
                np.testing.assert_allclose(shape.scale,scales[i],rtol=0,atol=2e-6)
                assert shape.parts
                for part in shape.parts:
                    if n=='dock':
                        m=part.material
                        np.testing.assert_allclose(m.base_color,albedo[i],rtol=0,atol=2e-6)
                        np.testing.assert_allclose([m.roughness,m.specular,m.metallic],
                            [float(params[n]['roughness'][i]),float(params[n]['specular'][i]),0.],atol=2e-6)
                        count+=1
    return dict(black=int((families=='black').sum()),white=int((families=='white').sum()),dock_parts_read=count,
                remote_scale_range=[float(r.min()),float(r.max())],dock_scale_range=[float(d.min()),float(d.max())],
                min_total_clearance_mm=clear.min(axis=0).tolist(),base_color_range=[float(albedo[:,0].min()),float(albedo[:,0].max())])

def paired_views(env,seed):
    raw=env.unwrapped
    def capture():
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        obs,_=env.reset(seed=seed,options={'reconfigure':True})
        camera=obs['sensor_data']['base_camera']
        seg=camera['segmentation'][...,0]
        mask=read(torch.isin(seg,raw._segmentation_ids_by_roi['dock'])).copy()
        image=read(camera['org_rgb']).copy()
        augmented=read(camera['rgb']).copy()
        k=obs['sensor_param']['base_camera']
        return dict(image=image,augmented=augmented,mask=mask,
                    tone=read(raw.object_parameters['dock']['color'])[:,0].copy(),
                    remote=read(raw.remote.pose.raw_pose).copy(),K=read(k['intrinsic_cv']).copy(),E=read(k['extrinsic_cv']).copy())
    a=capture()
    def flip(draw):
        altered=draw.copy()
        altered[:,0]=np.where(draw[:,0]>=.5,0.,1.)
        return dock_colors(altered)
    with patch.object(paper_dock_env,'dock_colors',flip):
        b=capture()
    for key in ('remote','K','E','mask'):
        np.testing.assert_allclose(a[key],b[key],rtol=0,atol=1e-5)
    assert np.array_equal(a['tone']<.5,b['tone']>.5)
    diffs=[];actor_diffs=[];blacks=[];whites=[]
    weights=np.array([.2126,.7152,.0722])
    for i in range(raw.num_envs):
        black,white=(a,b) if a['tone'][i]<.5 else (b,a)
        mask=black['mask'][i]
        def pixel_delta(channel):
            return float(np.median((white[channel][i][mask].astype(float)-black[channel][i][mask].astype(float))@weights))
        diffs.append(pixel_delta('image'));actor_diffs.append(pixel_delta('augmented'))
        blacks.append(black['image'][i]);whites.append(white['image'][i])
    assert np.median(diffs)>12 and np.median(actor_diffs)>5,(diffs,actor_diffs)
    out=Path('camera_samples');out.mkdir(exist_ok=True)
    idx=np.argsort(diffs)[[len(diffs)//4,len(diffs)//2,3*len(diffs)//4]]
    tile=np.vstack([np.hstack([row[i] for i in idx]) for row in (blacks,whites)])
    Image.fromarray(tile).resize((768,512),Image.Resampling.NEAREST).save(out/'actor_print_pair.png')
    return dict(lanes=raw.num_envs,matched_pose_and_camera=True,raw_luminance_delta_8bit=diffs,
                actor_luminance_delta_8bit=actor_diffs,example_lanes=idx.tolist())
