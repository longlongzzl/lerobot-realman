"""Verify that every displayed tile is the corresponding recorded policy RGB."""
import json,os,subprocess
from pathlib import Path
R=Path('/home/lpy/claude_exp/pa_cp3062_policy_rgb_22_20261126_r1')/'artifacts'
code=r'''
import json,subprocess,sys
from pathlib import Path
import imageio_ffmpeg
import numpy as np
a=Path(sys.argv[1])
meta=json.loads((a/'VIDEO_RESULT.json').read_text())
assert meta['video_source']=='actor observation rgb_0' and meta['added_observer_cameras']==0
assert meta['capture_tensor_shape']==[16,128,128,3] and meta['recorded_observation_images']==5136
video=a/meta['filename']
w,h=meta['width'],meta['height']
reference=np.load(a/'POLICY_RGB_CONTROL160.npy')
assert reference.shape==(16,128,128,3) and reference.dtype==np.uint8
ff=imageio_ffmpeg.get_ffmpeg_exe()
frame=subprocess.check_output([ff,'-hide_banner','-v','error','-i',str(video),
    '-vf','select=eq(n\\,160)','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
assert len(frame)==w*h*3
pixels=np.frombuffer(frame,dtype=np.uint8).reshape(h,w,3)
errors=[]
for lane in range(16):
    x=16+lane%4*392
    y=56+lane//4*424
    tile=pixels[y+1:y+384:3,x+1:x+384:3]
    assert tile.shape==reference[lane].shape
    errors.append(float(np.abs(tile.astype(np.int16)-reference[lane].astype(np.int16)).mean()))
assert max(errors)<8.,errors
print(json.dumps(dict(passed=True,tiles=16,verified_video_frame=160,source_dtype='uint8',source_shape=list(reference.shape),
    comparison='Decoded H.264 tile center samples compared to the exact saved policy RGB tensor.',
    max_tile_mean_abs_encoding_difference=max(errors))))
'''
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',code,str(R)],
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1'),
    stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=40)
assert p.returncode==0,p.stderr[-4000:]
print(p.stdout.strip())

