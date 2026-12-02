from pathlib import Path
import json
w=Path('/home/lpy/claude_exp/pa_closed20_mixed_video_20261130_r1')
a=Path('/home/lpy/lerobot-sim2real/experiments/pickcube_fleet8_20261010/runtime/mani_skill/envs/tasks/digital_twins/digital_twins')
v=w/'runtime/pick_anything_v11_contact_approach_20261018'
print(json.dumps(dict(assets=[(n,(a/n).exists()) for n in ('urdf','texture','move.glb')],parts={p.name:[l for l in p.read_text().splitlines() if ('VISDEX_' in l or 'ASSET_ROOT' in l or 'digital_twins' in l)][:15] for p in list((w/'runtime').glob('std_patch.py'))+[v/'pick_anything.py']},n=len(list((a/'urdf').glob('*/collision_model_vhacd.obj'))))))
