from pathlib import Path
import argparse
import subprocess
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from analyze import d,records
parser=argparse.ArgumentParser()
parser.add_argument('kind',choices=['audit','repair'])
parser.add_argument('--revision',default='r1')
args=parser.parse_args()
if args.kind=='audit':
    files=[d/'audit'/(x+'.npz') for x in ('ppo','reference_arm','reference_jaw','reference')]
    names=['PPO 臂 + PPO 爪','参考臂 + PPO 爪','PPO 臂 + 参考爪','参考臂 + 参考爪']
    title='同一普通起点 · 四组原生仿真对照'
    out=d/'普通起点_四组抓笔对照.mp4'
    labels=['原策略','仅替换臂','仅替换爪','物理参考']
else:
    folder=d/('pen_redo_grasp_20261201_'+args.revision)
    files=[d/'weights/eval_8194304_26120111.npz']+[folder/('eval_'+s+'_26120111.npz') for s in ['8194304','8259840']]
    names=['原始真值框 PPO','保持开度初始化 · 更新前','同一起点 · PPO 更新后']
    title='普通起点 · 确定性 PPO · 同一留出场景'
    out=d/('普通起点_PPO小步长训练前后.mp4' if args.revision=='r3' else '普通起点_PPO修正前后.mp4')
sz=268
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
header=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
a=[records(p) for p in files]
videos=[r.get('movie',r.get('video')) for r in a]
n=len(a)
w=sz*n
h=388
ff=d.parent.parent/'tmp/video_tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate','10','-i','-','-an','-vcodec','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
assert all(len(v)==150 for v in videos)
for frame in range(150):
    t=2*frame
    lane=0
    img=Image.new('RGB',(w,h),'#151a20')
    draw=ImageDraw.Draw(img)
    draw.text((8,3),title,font=header,fill='white')
    draw.text((w-106,6),f'{t*.05:5.1f} 秒',font=font,fill='#d3d9df')
    for j,(r,v,name) in enumerate(zip(a,videos,names)):
        x=j*sz
        draw.text((x+8,42),name,font=font,fill='#a7d6f5')
        img.paste(Image.fromarray(v[frame,lane]).resize((sz,sz),Image.Resampling.NEAREST),(x,70))
        cmd=r.get('action',r.get('mean'))
        frac=(np.clip(cmd[t,lane,-1],-1,1)+1)/2
        closed=r['gripper_closed_fraction'][t,lane]
        held=bool(r['is_grasped'][t,lane])
        draw.text((x+5,339),f'目标闭合 {frac:.0%}  实际 {closed:.0%}',font=font,fill='#f2f4f6')
        draw.text((x+5,362),f'距抓点 {r["grasp_target_dist"][t,lane]*1000:.1f} mm   '+('已夹持' if held else '未夹持'),font=font,fill='#9bdfa5' if held else '#c5cbd2')
    proc.stdin.write(img.tobytes())
proc.stdin.close()
assert proc.wait()==0
subprocess.run([str(ff),'-v','error','-i',str(out),'-f','null','-'],check=True)
print(out)
