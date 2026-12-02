import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parent
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12','-p','2222','py@166.111.86.36']
ffmpeg=root.parents[1]/'tmp/video_tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
runs={}
media={}
starts=[]
for variant,revision in zip(('original','waived'),sys.argv[1:]):
    remote='/data4/py/pen_ready_ppo_'+variant+'_20261127_'+revision+'/artifacts/'
    dst=root/variant
    dst.mkdir(exist_ok=True)
    for name in ['COMPLETED.json','ALIGNED.json','EVAL.json','evaluation.npz','history.jsonl','RESUMED.json','FIRST_KL.json']:
        raw=subprocess.check_output(ssh+['cat '+remote+name])
        digest=subprocess.check_output(ssh+['sha256sum '+remote+name]).decode().split()[0]
        assert hashlib.sha256(raw).hexdigest()==digest
        (dst/name).write_bytes(raw)
    history=[json.loads(x) for x in (dst/'history.jsonl').read_text().splitlines()]
    assert sum(x['transitions'] for x in history)==32768
    done=json.loads((dst/'COMPLETED.json').read_text())
    assert done['steps']==8096000
    aligned=json.loads((dst/'ALIGNED.json').read_text())
    starts.append(aligned)
    runs[variant]=dict(aligned=aligned,updates=done['updates']-done['base_updates'],
                       history=history,**json.loads((dst/'EVAL.json').read_text()))
    with np.load(dst/'evaluation.npz') as f:
        media[variant]={k:f[k] for k in ['frames','starts','first_tick','closure','pen','held']}
        for i,start in enumerate(f['starts']):
            offset=int(start-f['first_tick'])
            mask=f['ready'][offset:,i]
            actual=f['closure'][offset:,i]
            runs[variant]['scenes'][i]['peak_while_ready']=float(actual[mask].max())
            runs[variant]['scenes'][i]['mean_while_ready']=float(actual[mask].mean())
assert starts[0]['counts']==starts[1]['counts']==[32,32]
assert np.allclose(starts[0]['closure'],starts[1]['closure'],atol=.0001)
for scene in range(2):
    j=media['original']['starts'][scene]-media['original']['first_tick']
    assert np.allclose(media['original']['pen'][j,scene],media['waived']['pen'][j,scene],atol=.0001)
checkpoint_rows=[]
source=root.parent/'pen_segment_continuation_20261125/node_8063232/eval_8063232_223011.npz'
with np.load(source) as f:
    for i,t in enumerate([161,177]):
        c=f['original_gripper_closed_fraction'][t:,i]
        force=f['original_robot_pen_force'][t:,i]
        positions=f['original_pen'][t:,i,:2]
        checkpoint_rows.append(dict(start=t,mean_closure20=float(c[1:21].mean()),peak_closure=float(c.max()),
                                    max_force=float(force.max()),held_ticks=int(f['original_is_grasped'][t:,i].sum()),
                                    max_xy_mm=float(1000*np.linalg.norm(positions-positions[0],axis=1).max())))
(root/'results.json').write_text(json.dumps(dict(parent_checkpoint=checkpoint_rows,**runs),indent=2),encoding='utf8')
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
video=root/'两场景_原奖励与免罚对照.mp4'
proc=subprocess.Popen([str(ffmpeg),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','576x624','-r','10','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
for k in range(61):
    out=Image.new('RGB',(576,624),(20,23,28))
    draw=ImageDraw.Draw(out)
    for j,(variant,label) in enumerate([('original','原奖励'),('waived','对齐后免早闭罚分')]):
        m=media[variant]
        for i in range(2):
            fi=k+8*i
            a=Image.fromarray(m['frames'][fi,i]).resize((256,256),Image.Resampling.NEAREST)
            x=12+j*288
            y=4+i*310
            draw.text((x,y),f'场景 {i+1}  ·  {label}',font=font,fill='white')
            out.paste(a,(x,y+27))
            idx=1+2*fi
            draw.text((x,y+283),f'实测闭合 {100*m["closure"][idx,i]:.1f}%   {(2*k+1)/20:.2f} 秒',font=font,fill=(234,237,241))
    proc.stdin.write(out.tobytes())
proc.stdin.close()
assert proc.wait()==0
subprocess.run([str(ffmpeg),'-v','error','-i',str(video),'-f','null','-'],check=True)
print(json.dumps({k:[v['updates'],v['scenes']] for k,v in runs.items()}))
