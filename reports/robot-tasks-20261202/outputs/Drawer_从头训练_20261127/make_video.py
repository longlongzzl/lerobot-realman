"""Annotate real script camera frames with their aligned solver measurements."""
import json
from pathlib import Path
import cv2
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
out=root/'drawer_fresh_geometry_20261127_r1'
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
phase={'set_aperture':'调整开度','approach':'找把手','close':'夹住横杆','pull':'拉开'}
clips=[]
for seed in (3,2):
    cap=cv2.VideoCapture(str(out/f'script_{seed}.mp4'))
    frames=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    cap.release()
    rows=json.loads((out/f'script_{seed}.json').read_text())
    assert len(frames)==len(rows)//3
    clips.append((seed,frames,rows))
movie=out/'脚本实拍_拉开与柜体位移对照.mp4'
with imageio.get_writer(movie,fps=20/3,codec='libx264',macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
    for j in range(max(len(f) for _,f,_ in clips)):
        canvas=Image.new('RGB',(896,440),'#15191e')
        draw=ImageDraw.Draw(canvas)
        for side,(seed,frames,rows) in enumerate(clips):
            x=448*side
            idx=min(j,len(frames)-1)
            row=rows[3*idx+2]
            canvas.paste(Image.fromarray(frames[idx]).resize((448,320),Image.Resampling.LANCZOS),(x,39))
            label='通过' if seed==3 else '柜体超限'
            draw.text((x+10,5),f'脚本 · 起点 {seed}   {label}',font=font,fill='#abebc6' if seed==3 else '#ffbd9b')
            current=phase[row['phase']] if j<len(frames) else '结束（定格）'
            draw.text((x+10,361),f'{current}    抽屉拉出 {100*row["ext"]:.1f} cm',font=font,fill='white')
            draw.text((x+10,387),f'柜体位移 {1000*row["base"]:.1f} mm    双指夹持 {"是" if row["grasp"] else "否"}',font=small,fill='#e1e7ed')
            draw.text((x+10,411),f'截至此帧的禁止接触 {"有" if any(r["collision"] for r in rows[:3*idx+3]) else "无"}',font=small,fill='#c8d1d9')
        writer.append_data(np.asarray(canvas))
cap=cv2.VideoCapture(str(movie))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==max(len(f) for _,f,_ in clips)
cap.release()

