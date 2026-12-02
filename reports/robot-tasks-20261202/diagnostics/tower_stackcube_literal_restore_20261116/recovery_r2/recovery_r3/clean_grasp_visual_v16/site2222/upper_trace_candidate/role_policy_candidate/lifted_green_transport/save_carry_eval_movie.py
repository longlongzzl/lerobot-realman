"""Export the independently verified frozen learner's own episode for desktop playback."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2

here=Path(__file__).resolve().parent
it=int(sys.argv[1])
group=sys.argv[2]
assert group in ('fixed','heldout')
receipt=sys.argv[3] if len(sys.argv)>3 else 'export_carry_eval_%04d_%s.result.json'%(it,group)
reply=json.loads((here/receipt).read_bytes())
assert reply['rc']==0
video=reply['data']
assert video['iteration']==it and video['steps']==it*12288
movie=base64.b64decode(video['media'],validate=True)
assert hashlib.sha256(movie).hexdigest()==video['sha256']
folder=Path('D:/codex_project/机器人/outputs/Tower_三木块_PPO_20261126/绿块搬运奖励')
folder.mkdir(parents=True,exist_ok=True)
path=folder/('Tower_HOME_%d_%s_%d_lane%02d.mp4'%(video['steps'],group,video['seed'],video['lane']))
if path.is_file():
    assert path.read_bytes()==movie
else:
    path.write_bytes(movie)
cap=cv2.VideoCapture(str(path))
count=0
while True:
    ok,frame=cap.read()
    if not ok:
        break
    assert frame.shape==(128,128,3)
    count+=1
cap.release()
assert count==video['frames']>0
print(json.dumps(dict(file=str(path),frames=count,seed=video['seed'],lane=video['lane'],full=video['full'],
                      ordered=video['ordered'],step=video['steps'],sha=video['sha256']),ensure_ascii=False))
