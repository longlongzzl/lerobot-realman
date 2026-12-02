import base64
from pathlib import Path

root=Path(__file__).resolve().parent
old_job='pa_cp3062_grasp_grid_22_20261126_r2'
job='pa_cp3062_policy_rgb_22_20261126_r1'
old_video='CP3062_grasp_eval_4x4_seed300104.mp4'
video='CP3062_training_view_4x4_seed300104.mp4'
old_module='record_cp3062_grasp_grid_video.py'
module='record_cp3062_policy_rgb_video.py'

recorder=(root/old_module).read_text(encoding='ascii')
recorder=recorder.replace('import json\n','import hashlib\nimport json\n',1)
recorder=recorder.replace('TILE_WIDTH, TILE_HEIGHT, STRIP = 448, 336, 32','TILE_WIDTH, TILE_HEIGHT, STRIP = 384, 384, 32')
start=recorder.index('def camera_images(')
stop=recorder.index('def lane_label(',start)
recorder=recorder[:start]+'''def policy_rgb(observation):
    pixels=observation["rgb_0"].detach().cpu().numpy()
    assert pixels.shape==(16,128,128,3) and pixels.dtype==np.uint8,(pixels.shape,pixels.dtype)
    return pixels


'''+recorder[stop:]
recorder=recorder.replace('PickAnything   /   CP3062   /   Fixed scene group 300104','CP3062   /   Policy RGB   /   Scene group 300104')
recorder=recorder.replace('        board.paste(Image.fromarray(pixels[lane]),(x,y))',
'''        tile=Image.fromarray(pixels[lane]).resize((TILE_WIDTH,TILE_HEIGHT),Image.Resampling.NEAREST)
        board.paste(tile,(x,y))''')
recorder=recorder.replace(old_video,video)
recorder=recorder.replace('    match_count=0','    rgb_hash=hashlib.sha256()\n    rgb_frames=0\n    match_count=0')
recorder=recorder.replace('                board=compose(camera_images(env),cases,tick,fps,grasp,flags["lift"],flags["held"],header_font,label_font)',
'''                pixels=policy_rgb(obs)
                rgb_hash.update(pixels.tobytes(order="C"))
                rgb_frames+=len(pixels)
                board=compose(pixels,cases,tick,fps,grasp,flags["lift"],flags["held"],header_font,label_font)
                if tick==160:
                    np.save(root/"artifacts"/"POLICY_RGB_CONTROL160.npy",pixels)''')
recorder=recorder.replace('    assert len(physical_frames)==HORIZON+1 and len(live_flags)==HORIZON',
'''    assert len(physical_frames)==HORIZON+1 and len(live_flags)==HORIZON
    assert rgb_frames==(HORIZON+1)*16''')
recorder=recorder.replace('        deterministic_actor=True,labels_from_video_trajectory=True,interventions=0,model_ids_and_scale_match=True,budget=ledger))',
'''        deterministic_actor=True,labels_from_video_trajectory=True,interventions=0,model_ids_and_scale_match=True,
        video_source="actor observation rgb_0",capture_tensor_shape=[16,128,128,3],recorded_observation_images=rgb_frames,
        rgb_sequence_sha256=rgb_hash.hexdigest(),added_observer_cameras=0,budget=ledger))''')
compile(recorder,module,'exec')
(root/module).write_text(recorder,encoding='ascii')

stage=(root/'stage_pa_cp3062_grasp_grid_22_remote.py').read_text(encoding='utf-8').replace(old_job,job)
idx=stage.index("retired=BASE/")
stage=stage[:idx]+stage[stage.index("pinned=read(P/",idx):]
idx=stage.index("save(R/'PRIOR_RECORDING_COST.json'")
stage=stage[:idx]+stage[stage.index("(R/'record_cp3062",idx):]
lines=stage.splitlines()
i=next(i for i,l in enumerate(lines) if l.startswith("patch(' import gymnasium as gym'"))
j=next(j for j,l in enumerate(lines) if l.startswith('assert w.count("ROOT/'))
stage='\n'.join(lines[:i]+lines[j:])+'\n'
stage=stage.replace(old_module,module).replace(old_module[:-3],module[:-3])
s=stage.index('base64.b64decode(')+len('base64.b64decode(')
t=stage.index('))',s)
stage=stage[:s]+repr(base64.b64encode(recorder.encode()).decode())+stage[t:]
stage=stage.replace("compile(w,str(R/'replay_worker.py'),'exec')",
                    "assert 'human_render_camera_configs' not in w and 'render_mode=' not in w\ncompile(w,str(R/'replay_worker.py'),'exec')")
stage=stage.replace('canvas=Image.new(\'RGB\',(1848,1568))',
'''canvas=Image.new('RGB',(1592,1760))
import numpy as np
with np.load(Path(sys.argv[1]).parent/'first40_actual_transitions.npz') as z:
    assert z['rgb_0'].shape[1:]==(128,128,3) and z['rgb_0'].dtype==np.uint8''')
stage=stage.replace('checkpoint_sha256=SHA,lanes=16,**cpu','checkpoint_sha256=SHA,lanes=16,video_source="rgb_0",added_observer_cameras=0,**cpu')
compile(stage,'stage_pa_cp3062_policy_rgb_22_remote.py','exec')
(root/'stage_pa_cp3062_policy_rgb_22_remote.py').write_text(stage,encoding='utf-8')

registration=(root/'register_pa_cp3062_grasp_grid_22_remote.py').read_text(encoding='utf-8').replace(old_job,job)
registration=registration.replace('render-only camera','recorded policy RGB input').replace('16-env GPU replay; conservative admission guard includes a render-only observer camera','16-env native replay with policy RGB capture')
registration=registration.replace('给我搞一个4×4的评估视频看看','重录 就用训练视角。')
compile(registration,'register_pa_cp3062_policy_rgb_22_remote.py','exec')
(root/'register_pa_cp3062_policy_rgb_22_remote.py').write_text(registration,encoding='utf-8')

monitor=(root/'poll_pa_cp3062_grasp_grid_22_remote.py').read_text(encoding='ascii').replace(old_job,job).replace(old_video,video)
monitor=monitor.replace("    assert info['stats']['episodes']==16 and info['labels_from_video_trajectory']",
'''    assert info['stats']['episodes']==16 and info['labels_from_video_trajectory']
    assert info['video_source']=='actor observation rgb_0' and info['added_observer_cameras']==0
    assert info['capture_tensor_shape']==[16,128,128,3] and info['recorded_observation_images']==5136''')
(root/'poll_pa_cp3062_policy_rgb_22_remote.py').write_text(monitor,encoding='ascii')

fetch=(root/'fetch_pa_cp3062_grasp_grid_22.py').read_text(encoding='ascii').replace(old_job,job).replace(old_video,video)
fetch=fetch.replace('poll_pa_cp3062_grasp_grid_22_remote_22.json','poll_pa_cp3062_policy_rgb_22_remote_22.json')
fetch=fetch.replace('PA_CP3062_GRASP_EVAL_4X4_20261126','PA_CP3062_TRAIN_VIEW_4X4_20261126')
fetch=fetch.replace('pa_cp3062_grasp_grid_20261126','pa_cp3062_policy_rgb_20261126')
fetch=fetch.replace("and info['labels_from_video_trajectory']","and info['labels_from_video_trajectory']\nassert info['video_source']=='actor observation rgb_0' and info['added_observer_cameras']==0")
(root/'fetch_pa_cp3062_policy_rgb_22.py').write_text(fetch,encoding='ascii')

