from pathlib import Path
import cv2,numpy as np
o=Path(r'D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标')
c=cv2.VideoCapture(str(next(o.glob('*第410轮*.mp4'))))
out=[]
for sec in (0,3,6,9,12,14):
    c.set(cv2.CAP_PROP_POS_FRAMES,5*sec)
    good,a=c.read();assert good
    out.append(cv2.resize(a,(250,250)))
c.release()
p=Path(r'D:/codex_project/机器人/tmp/tower_cp410_height_frames.jpg')
cv2.imencode('.jpg',np.vstack((np.hstack(out[:3]),np.hstack(out[3:]))))[1].tofile(p)

