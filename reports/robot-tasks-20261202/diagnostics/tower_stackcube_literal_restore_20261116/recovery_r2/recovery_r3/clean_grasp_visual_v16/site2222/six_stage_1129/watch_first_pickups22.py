"""Keep the actual PPO replay for the first official red grasp and first stable lift."""
import json,os,sys,subprocess,time
from pathlib import Path
h=Path(__file__).resolve().parent
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
note=out/'抓取里程碑.json'
events=json.loads(note.read_bytes()) if note.exists() else {}
while not ('red_lift' in events):
    snap=json.loads((out/'训练进度.json').read_bytes())
    if snap.get('status') in ('cancelled','failed','stopped','held'):break
    ev=snap.get('latest',{})
    counts=ev.get('now',{})
    new=[k for k in ('red_grip','red_lift') if k not in events and counts.get(k,0)]
    if new:
        it=ev['it']
        evidence=out/('第一抓诊断_'+str(ev['step'])+'.json')
        if not evidence.is_file():
            proc=subprocess.run([sys.executable,'-B','-X','utf8',str(h/'checkpoint_probe.py'),str(it),'8'],cwd=h)
            if proc.returncode:raise RuntimeError(('checkpoint replay failed',it,proc.returncode))
        clip=json.loads(evidence.read_bytes())
        for k in new:events[k]=dict(official=ev,cross_site_video=clip['video'],replay=clip['current'])
        tmp=note.with_suffix('.pending');tmp.write_text(json.dumps(events,ensure_ascii=False,indent=2),'utf8');os.replace(tmp,note)
    if snap.get('status')=='completed':break
    time.sleep(60)

