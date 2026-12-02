from pathlib import Path
import base64,hashlib,io,json,os,subprocess
import cv2, imageio_ffmpeg, numpy as np
r=Path(r'D:/codex_project/机器人/diagnostics/stack_deploy_20261031')/'export_latest_carry_camera22_22.json'
v=json.loads(r.read_bytes())['data']
raw=base64.b64decode(v['payload'],validate=True)
assert hashlib.sha256(raw).hexdigest()==v['digest']
with np.load(io.BytesIO(raw),allow_pickle=False) as f: frames=f['rgb']
dir=Path(r'D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标')
dest=dir/('Tower_第%d轮_%d步_场景%d_第%d局.mp4'%(v['iteration'],v['steps'],v['seed'],v['lane']+1))
tmp=dest.with_suffix('.pending.mp4')
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','128x128','-r','5','-i','pipe:0','-vf','scale=512:512:flags=bicubic','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
subprocess.run(cmd,input=np.ascontiguousarray(frames).tobytes(),check=True)
cap=cv2.VideoCapture(str(tmp));assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-5)<.01
i=0
while True:
    ok,img=cap.read()
    if not ok:break
    assert img.shape==(512,512,3)
    small=cv2.resize(img[:,:,::-1],(128,128),interpolation=cv2.INTER_AREA)
    assert np.abs(frames[i].astype(float)-small).mean()<10
    i+=1
cap.release()
assert i==v['frame_count'] and i>1
os.replace(tmp,dest)
print(json.dumps(dict(path=str(dest),valid_frames=i,seconds=i/5,bytes=dest.stat().st_size),ensure_ascii=False))
