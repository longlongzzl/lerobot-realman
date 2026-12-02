import sys,json,base64,hashlib
from pathlib import Path
import cv2
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from zz_run import run
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/指腹闭爪修复')
r=run('zz',h/'export_pad_verified_movies.py');assert r['rc']==0,r.get('stderr')
d=r['data']
for m,v in d.items():
    raw=base64.b64decode(v.pop('media'),validate=True)
    assert hashlib.sha256(raw).hexdigest()==v['sha']
    f=out/('红块锁臂闭爪对照.mp4' if m=='red' else '冻结1127自然回放.mp4')
    f.write_bytes(raw)
    cap=cv2.VideoCapture(str(f));assert cap.isOpened()
    frames=0
    while True:
        ok,img=cap.read()
        if not ok:break
        assert img.shape==(128,128,3);frames+=1
    cap.release()
    assert frames==v['frames'] and frames>0
    v['file']=str(f)
(out/'录像核验.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),'utf8')
print(json.dumps({m:dict(frames=v['frames'],first=v['first_ticks']) for m,v in d.items()}))

