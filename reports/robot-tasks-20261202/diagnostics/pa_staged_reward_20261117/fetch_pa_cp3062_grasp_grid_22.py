"""Download and decode the finished native 4-by-4 evaluation video."""
import hashlib,importlib.util,json,re,shlex,subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
project=root.parents[1]
receipt=json.loads((root/'poll_pa_cp3062_grasp_grid_22_remote_22.json').read_text(encoding='utf-8'))
assert receipt['rc']==0,receipt['stderr']
verified=receipt['data']
assert verified['status']=='completed' and verified['exit_code']==0 and verified['lease_status']=='idle'
info=verified['VIDEO_RESULT.json']
name='CP3062_grasp_eval_4x4_seed300104.mp4'
assert info['filename']==name and info['frames']==351 and info['labels_from_video_trajectory']
remote_path='/home/lpy/claude_exp/pa_cp3062_grasp_grid_22_20261126_r2/artifacts/'+name

out=project/'outputs'/'PA_CP3062_GRASP_EVAL_4X4_20261126'
scratch=project/'tmp'/'pa_cp3062_grasp_grid_20261126'
out.mkdir(parents=True,exist_ok=True);scratch.mkdir(parents=True,exist_ok=True)
video=out/name
partial=out/(name+'.part')
ffmpeg=project/'tmp'/'video_tools'/'imageio_ffmpeg'/'binaries'/'ffmpeg-win-x86_64-v7.1.exe'

spec=importlib.util.spec_from_file_location('remote',root.parent/'stack_deploy_20261031'/'remote.py')
remote=importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
opts=remote.HOSTS['22']
args=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=30',
      '-o','ServerAliveInterval=25','-p',opts['port'],'-b','192.168.101.41']
if 'key' in opts:
    args+=['-o','IdentitiesOnly=yes','-i','C:/Users/86156/.ssh/'+opts['key']]
if 'known' in opts:
    args+=['-o','UserKnownHostsFile='+str(project/opts['known'])]
args.extend([opts['user'],'cat -- '+shlex.quote(remote_path)])
cmd=['D:/Program Files/Git/bin/bash.exe','--noprofile','--norc','-c','exec '+shlex.join(args)]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

if video.exists():
    assert video.stat().st_size==info['bytes'] and digest(video)==verified['sha256']
else:
    with partial.open('wb') as f:
        res=subprocess.run(cmd,stdout=f,stderr=subprocess.PIPE,timeout=240)
    assert res.returncode==0,res.stderr.decode(errors='replace')
    assert partial.stat().st_size==info['bytes'] and digest(partial)==verified['sha256']
    partial.replace(video)

p=subprocess.run([str(ffmpeg),'-hide_banner','-v','error','-nostats','-progress','pipe:1',
        '-i',str(video),'-map','0:v:0','-an','-f','null','-'],capture_output=True,text=True,timeout=120)
assert p.returncode==0,p.stderr
counts=re.findall(r'^frame=(\d+)\s*$',p.stdout,re.M)
assert counts and int(counts[-1])==info['frames']
preview=scratch/'grid_mid.jpg'
p=subprocess.run([str(ffmpeg),'-hide_banner','-v','error','-y','-ss','10','-i',str(video),
                  '-frames:v','1','-vf','scale=1130:-2','-q:v','2',str(preview)],
                 capture_output=True,text=True,timeout=30)
assert p.returncode==0,p.stderr
(out/'VIDEO_VERIFIED.json').write_text(json.dumps(dict(remote=verified,local_frames_decoded=int(counts[-1]),
    local_video=str(video),sha256=digest(video)),indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(video=str(video),preview=str(preview),frames=int(counts[-1]),sha=verified['sha256'])))

