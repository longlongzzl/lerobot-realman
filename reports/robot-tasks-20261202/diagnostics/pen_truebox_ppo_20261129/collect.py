from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
d=Path(__file__).resolve().parent
job=sys.argv[1]
step=sys.argv[2]
transfer=job.startswith('eval_pen_oracle_transfer_')
assert (transfer or job.startswith('pen_oracle_ppo_')) and job.replace('_','').isalnum() and step.isdecimal()
src='/data4/py/'+job+'/artifacts/'
out=d/job
out.mkdir(exist_ok=True)
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
files=['EVAL_'+step+'.json','evaluation_'+step+'.npz']
if transfer:
    files+=['COMPLETED.json']
else:
    files+=['BEFORE.json','ALIGNED.json','FIRST_KL.json','history.jsonl']
for name in files:
    data=subprocess.check_output(ssh+['cat '+src+name])
    if name!='history.jsonl':
        assert subprocess.check_output(ssh+['sha256sum '+src+name]).decode().split()[0]==hashlib.sha256(data).hexdigest()
    (out/name).write_bytes(data)
with np.load(out/('evaluation_'+step+'.npz')) as a:
    starts=a['starts'];t0=int(a['first_tick'])
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    ff=d.parents[1]/'tmp/video_tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
    video=out/('真实框抓笔_'+step+'.mp4')
    p=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','576x326','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    for k in range(61):
        im=Image.new('RGB',(576,326),(20,24,29))
        draw=ImageDraw.Draw(im)
        for i in range(2):
            fi=k+(int(starts[i])-t0)//2
            t=1+2*fi
            x=12+i*288
            im.paste(Image.fromarray(a['frames'][fi,i]).resize((256,256)),(x,31))
            draw.text((x,3),f'场景 {i+1}  ·  真实框 PPO',font=font,fill='white')
            draw.text((x,289),f'闭合 {100*a["closure"][t,i]:.1f}%  持笔 {int(a["held"][t,i])}  {(2*k+1)/20:.2f}s',font=font,fill='white')
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait()==0
    subprocess.run([str(ff),'-v','error','-i',str(video),'-f','null','-'],check=True)
print((out/('EVAL_'+step+'.json')).read_text())
