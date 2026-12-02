from pathlib import Path
import json,hashlib
work=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
old=Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')
gate=json.loads((work/'artifacts/native/NATIVE_REWARD_GATE.json').read_bytes())
proof=gate['visual'];material=proof['materials']
assert gate['passed'] and gate['reward_version']=='tower_green_postlift_stack_v1'
assert all((work/n).read_bytes()==(old/n).read_bytes() for n in ('TRAIN_ENV.json','visual_binding.py','full_task_factory.py','inputs/tower4_env.py'))
assert proof['backgrounds']==40670 and proof['table_textures']==647 and proof['replaced_background_pixels']>0 and proof['changed_foreground_pixels']==0
assert all(p and changed==0 for p,changed in proof['blocks_visible_and_changed'].values())
assert all(material[k]['roughness'][1]>material[k]['roughness'][0] and material[k]['specular'][1]>material[k]['specular'][0] for k in ('red','blue','green'))
assert material['table']['textured_parts']>0
assert proof['fixed_camera'] and not proof['extra_image_color_augmentation']
print(json.dumps(dict(backgrounds=proof['backgrounds'],table_textures=proof['table_textures'],light_samples=proof['global_light'],
    materials=material,fixed_base_rgb=dict(red=[.85,.12,.10],blue=[.10,.25,.85],green=[.12,.75,.20]),
    rendered_changed_background=proof['replaced_background_pixels'],changed_foreground=proof['changed_foreground_pixels'],
    visible_block_pixels=proof['blocks_visible_and_changed'],fixed_camera=proof['fixed_camera'],extra_image_color_augmentation=proof['extra_image_color_augmentation'])))
