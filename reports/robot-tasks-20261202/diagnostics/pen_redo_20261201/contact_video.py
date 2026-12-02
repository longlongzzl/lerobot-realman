"""Matched native-motion magnification around the pen, using a fixed crop."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from analyze import d, records
good,bad=[records(d/'reward'/(n+'.npz')) for n in ('reference','across2')]
ff=d.parent.parent/'tmp/video_tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
out=d/'夹笔近看_对准与横偏2毫米.mp4'
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
p=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','704x328','-framerate','10','-i','-','-an','-vcodec','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
lane=0
for t in range(120,300,2):
    img=Image.new('RGB',(704,328),'#151a20');draw=ImageDraw.Draw(img)
    for col,(label,r) in enumerate([('物理参考 · 对准',good),('物理参考 · 横向偏 2 mm',bad)]):
        x=352*col
        draw.text((x+8,4),label,font=font,fill='white')
        # Native boxes are y0,x0,y1,x1. Use one fixed viewport in both
        # columns, so camera motion cannot conceal the pen's displacement.
        frame=Image.fromarray(r['movie'][t//2,lane])
        view=frame.crop((22,64,110,128)).resize((352,256),Image.Resampling.NEAREST)
        img.paste(view,(x,34))
        held=np.flatnonzero(r['is_grasped'][:,lane]);contact=np.flatnonzero(r['robot_pen_force'][:,lane]>=.05)
        drift=1000*np.linalg.norm(r['pen'][held[0],lane,:3]-r['pen'][contact[0]-1,lane,:3])
        closed=r['gripper_closed_fraction'][t,lane]
        status=f'首次夹持位移 {drift:.2f} mm' if t>=held[0] else '等待首次夹持'
        draw.text((x+7,295),f'{t/20:.1f} 秒   闭合 {closed:.0%}   {status}',font=small,fill='#e9eef3')
    p.stdin.write(img.tobytes())
p.stdin.close();assert p.wait()==0
subprocess.run([str(ff),'-v','error','-i',str(out),'-f','null','-'],check=True)
print(out)
