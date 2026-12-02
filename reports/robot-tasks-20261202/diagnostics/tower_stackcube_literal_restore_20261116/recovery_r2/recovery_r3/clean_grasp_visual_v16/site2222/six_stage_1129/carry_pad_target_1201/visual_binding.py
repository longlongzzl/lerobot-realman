"""Read-only observations of the renderer used by the actor."""
import numpy as np
import torch
from sapien.render import RenderBodyComponent

def rendered_input(env, rgb, segmentation, composite):
    ids = segmentation[..., 0]
    keep = torch.isin(ids, env._segmentation_ids_to_keep)
    changed = (rgb != composite).any(-1)
    objects = {}
    for name, actor in [('red', env.physical_a), ('blue', env.physical_b), ('green', env.cube_c)]:
        mask = torch.isin(ids, actor.per_scene_id)
        objects[name] = [int(mask.sum()), int((mask & changed).sum())]
    return dict(background_pixels=int((~keep).sum()), replaced_background_pixels=int((~keep & changed).sum()),
                changed_foreground_pixels=int((keep & changed).sum()), blocks_visible_and_changed=objects)

def inspect(env):
    proof = dict(env._visual_binding)
    assert env.use_background_randomlization and env.use_table_texture_randomization
    assert env.rgb_overlay_mode == 'background' and len(env._background_images)==40670 and len(env._table_textures)==647
    assert proof['replaced_background_pixels'] > 0 and proof['changed_foreground_pixels']==0
    assert all(total>0 and changed==0 for total, changed in proof['blocks_visible_and_changed'].values())
    materials={}
    actors=[('red',env.physical_a,(.85,.12,.10)),('blue',env.physical_b,(.10,.25,.85)),('green',env.cube_c,(.12,.75,.20)),('table',env.table_scene.table,None)]
    for name,actor,color in actors:
        rough=[]; spec=[]; textured=0
        for raw in actor._objs:
            body=getattr(raw,'entity',raw).find_component_by_type(RenderBodyComponent)
            for shape in body.render_shapes:
                for part in shape.parts:
                    mat=part.material
                    if color is not None:
                        assert np.allclose(np.asarray(mat.base_color)[:3],color,atol=1e-5)
                    else:
                        textured += int(mat.base_color_texture is not None)
                    rough.append(float(mat.roughness)); spec.append(float(mat.specular))
        assert rough and min(rough)>=.3-1e-5 and max(rough)<=.9+1e-5 and min(spec)>=0 and max(spec)<=1
        if color is not None and env.num_envs>1:
            assert max(rough)>min(rough) and max(spec)>min(spec)
        if color is None: assert textured>0
        materials[name]=dict(roughness=[min(rough),max(rough)],specular=[min(spec),max(spec)],textured_parts=textured)
    proof.update(materials=materials,backgrounds=len(env._background_images),table_textures=len(env._table_textures),
                 global_light=env._light_samples, fixed_camera=True, extra_image_color_augmentation=False)
    assert env._light_samples['ambient'][0] >= .1-1e-6 and env._light_samples['elevation_deg'][0] >= 30-1e-5
    return proof
