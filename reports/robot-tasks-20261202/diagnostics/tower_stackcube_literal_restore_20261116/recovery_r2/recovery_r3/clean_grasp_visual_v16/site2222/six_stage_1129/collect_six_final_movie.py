import sys,time,hashlib,base64,json,os
from pathlib import Path
import cv2
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from zz_run import run
def rpc(name):
    ans=run('zz',h/(name+'.py'))
    if ans['rc']:raise RuntimeError(ans['stderr'][-1200:])
    return ans['data']
last=None
while True:
    st=rpc('six_final_movie_progress')
    if st['status']!=last or st['native']!=prev:
        print(json.dumps(st,ensure_ascii=False),flush=True)
    last,prev=st['status'],st['native']
    if st['status']=='completed' and st['receipt']:break
    if st['status'] in ('failed','held','cancelled','stopped','blocked'):raise RuntimeError(st)
    time.sleep(35)
video=rpc('export_six_final_movie')
raw=base64.b64decode(video.pop('media'),validate=True)
assert hashlib.sha256(raw).hexdigest()==video['sha256']
assert (video['iteration'],video['steps'],video['seed'],video['lane'])==(2441,29995008,30001,0)
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/PPO数值修复')
path=out/'Tower_HOME_29995008_fixed_30001_lane00.mp4'
if path.exists():assert path.read_bytes()==raw
else:
    temp=path.with_suffix('.part.mp4')
    temp.write_bytes(raw);os.replace(temp,path)
cap=cv2.VideoCapture(str(path))
assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS);frames=0
while True:
    ok,frame=cap.read()
    if not ok:break
    assert frame.shape==(128,128,3)
    frames+=1
cap.release()
assert frames==video['frames'] and frames>0 and fps>0
proof=dict(video,path=str(path),fps=fps,seconds=frames/fps)
(out/'最终权重录像.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),'utf8')
print(json.dumps(proof,ensure_ascii=False),flush=True)
