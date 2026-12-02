from pathlib import Path
import json,subprocess,shlex,hashlib,re
r=Path.cwd();root=r.parents[1];out=root/'outputs/PA_CURRENT_TRAIN_VIEW_4X4_20261130';out.mkdir(exist_ok=True)
rec=json.loads((r/'poll_current_video22_22.json').read_text(encoding='utf8'))['data'];info=rec['VIDEO.json']
name='PA_4177920_train_view_4x4.mp4';native=root/'tmp/pa_current_video_20261130/native.mp4'
args=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-b','192.168.101.41','-i','C:/Users/86156/.ssh/codex_readonly_22_v2_ed25519','-o','IdentitiesOnly=yes','lpy@172.31.128.211','cat /home/lpy/claude_exp/pa_closed20_video_20261130_r1/artifacts/PA_current_train_view_4x4.mp4']
with native.open('wb') as f:subprocess.run(['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(args)],stdout=f,check=True,timeout=120)
assert hashlib.sha256(native.read_bytes()).hexdigest()==info['sha256']
ff=root/'tmp/video_tools/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
video=out/name
subprocess.run([str(ff),'-v','error','-y','-i',str(native),'-an','-c:v','libx264','-threads','4','-preset','fast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True,timeout=120)
p=subprocess.run([str(ff),'-v','error','-progress','pipe:1','-i',str(video),'-map','0:v:0','-f','null','-'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=90)
assert p.returncode==0,p.stderr
frames=re.findall(r'^frame=(\d+)',p.stdout,re.M);assert int(frames[-1])==321
subprocess.run([str(ff),'-v','error','-y','-ss','8','-i',str(video),'-frames:v','1',str(out/'preview.jpg')],check=True,timeout=20)
(out/'VIDEO_VERIFIED.json').write_text(json.dumps(dict(info=info,decoded_frames=321,recording_host='22',native_exit=-11,note='Native process exited with SIGSEGV after video writer closed and receipt was saved. Full local video decode passed.',delivered_sha256=hashlib.sha256(video.read_bytes()).hexdigest()),indent=2),encoding='utf8')
print(video,video.stat().st_size)
