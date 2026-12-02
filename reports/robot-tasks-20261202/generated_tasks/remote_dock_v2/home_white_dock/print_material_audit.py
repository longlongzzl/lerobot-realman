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
from print_material import WHITE

def read(tensor):
    return tensor.detach().cpu().numpy()

def geometry(env):
    params=env.object_parameters
    albedo=read(params['dock']['color'])
    families=np.where(albedo[:,0]<.5,'black','white')
    assert np.array_equal(albedo[:,0],albedo[:,1]) and np.array_equal(albedo[:,0],albedo[:,2])
    np.testing.assert_allclose(albedo[:,:3],WHITE,atol=1e-6)
    assert np.all(albedo[:,3]==1)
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

