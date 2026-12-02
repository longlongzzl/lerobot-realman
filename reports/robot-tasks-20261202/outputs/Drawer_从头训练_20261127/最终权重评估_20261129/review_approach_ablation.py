"""Summarize paired runs and render the same natural-start lane for both native policies."""
import json
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main(root):
    report=json.loads((root/'approach.json').read_text())
    traces={}
    for tag,row in report.items():
        with np.load(root/(tag+'.npz')) as archive:
            trace=archive['trace']
        assert trace.shape==(160,32,15)
        assert np.isfinite(trace[:,:,:6]).all()
        distance=np.linalg.norm(trace[:,:,:3],axis=2)
        clean=trace[:,:,5]==0
        held=trace[:,:,4]>0
        assert int(held.any(0).sum())==row['grasp']
        row['clean_within30mm']=int(((distance<=.03) & clean).any(0).sum())
        row['clean_within15mm']=int(((distance<=.015) & clean).any(0).sum())
        row['pregrasp_median_dist_mm_by_step']={}
        for step in [5,10,20,40]:
            eligible=~held[:step].any(0) & clean[step-1]
            row['pregrasp_median_dist_mm_by_step'][str(step)]=dict(
                n=int(eligible.sum()),
                mm=float(1000*np.median(distance[step-1,eligible])) if eligible.any() else None)
        traces[tag]=trace
    (root/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    tags=('v44','current')
    captures=[cv2.VideoCapture(str(root/(tag+'.mp4'))) for tag in tags]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    dest=root/'同一起点_V44与当前策略.mp4'
    with imageio.get_writer(dest,fps=10,codec='libx264',macro_block_size=1) as writer:
        for i in range(80):
            canvas=Image.new('RGB',(640,390),(22,25,28))
            draw=ImageDraw.Draw(canvas)
            for col,(tag,title,cap) in enumerate(zip(tags,('V44','当前纯抓取策略'),captures)):
                ok,bgr=cap.read()
                assert ok
                img=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize((320,320),Image.Resampling.BILINEAR)
                canvas.paste(img,(320*col,35))
                draw.text((10+320*col,3),title,font=font)
                state=traces[tag][2*i,0]
                cm=np.linalg.norm(state[:3])*100
                label='夹住' if state[4] else '未夹住'
                draw.text((10+320*col,356),f'{(2*i+1)/20:.2f} 秒   {cm:.1f} cm   {label}',font=font)
            writer.append_data(np.asarray(canvas))
    for cap in captures:
        cap.release()
    cap=cv2.VideoCapture(str(dest))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT)==80 and cap.get(cv2.CAP_PROP_FPS)==10
    cap.set(cv2.CAP_PROP_POS_FRAMES,79)
    assert cap.read()[0]
    cap.release()


if __name__=='__main__':
    main(Path(sys.argv[1]))
