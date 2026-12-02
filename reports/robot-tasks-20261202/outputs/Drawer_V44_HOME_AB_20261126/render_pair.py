"""Annotate actual policy-camera rollouts with synchronized native measurements."""
from pathlib import Path
import json,re
import cv2
import imageio.v2 as io
import numpy as np
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parent
modes=['absolute','current_delta'];seed=761101
def font(n):
    f=Path('C:/Windows/Fonts/msyh.ttc')
    return ImageFont.truetype(str(f),n)
large,sm=font(21),font(16)
clips=[]
for mode in modes:
    file,=root.glob(f'{mode}_{seed}_lane*.mp4')
    lane=int(re.search(r'lane(\d+)',file.name)[1])
    case=next(c for c in json.loads((root/(mode+'_natural.json')).read_text())['cases'] if c['seed']==seed)
    frames=io.mimread(str(file),memtest=False)
    assert len(frames)==60 and all(f.shape[:2]==(128,128) for f in frames)
    h=np.load(root/(mode+f'_natural_{seed}.npz'))['history'][:,lane,:]
    assert h[-1,9]>=10
    clips.append((lane,case,h,frames))
output=root/'V44_两种夹爪_自然起点归位.mp4'
sheet=[]
with io.get_writer(str(output),fps=5,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1','-pix_fmt','yuv420p']) as wr:
    for i in range(60):
        t=4*i
        im=Image.new('RGB',(672,436),(20,25,31));dr=ImageDraw.Draw(im)
        for j,(lane,case,h,frames) in enumerate(clips):
            x=j*336+8
            img=Image.fromarray(frames[i]).resize((320,320),Image.Resampling.BICUBIC)
            im.paste(img,(x,40))
            dr.text((x,7),['绝对夹爪','当前位置 + 增量'][j],font=large,fill='white')
            status='V44 抓取 / 拉开' if h[t,2]<.5 else ('已回稳' if h[t,9]>=10 else '回位策略')
            dr.text((x,365),f'{(t+1)/20:.1f} 秒   {status}   ·   场景 {lane}',font=sm,fill=(126,222,195))
            dr.text((x,390),f'最大关节误差 {h[t,3]:.3f} rad',font=sm,fill='white')
            dr.text((x,412),f'指间距 {h[t,5]*100:.1f} cm   抽屉开度 {h[t,8]*100:.1f} cm',font=sm,fill='white')
        wr.append_data(np.array(im))
        if i in [0,18,26,56]:sheet.append(im.copy().resize((504,327)))
assert cv2.VideoCapture(str(output)).isOpened()
preview=Image.new('RGB',(1008,654))
for i,img in enumerate(sheet):preview.paste(img,(i%2*504,i//2*327))
preview.save(root/'paired_preview.jpg',quality=90)

