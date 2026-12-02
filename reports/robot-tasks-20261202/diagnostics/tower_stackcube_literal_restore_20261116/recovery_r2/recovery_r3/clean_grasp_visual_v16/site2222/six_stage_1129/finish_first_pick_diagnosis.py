from pathlib import Path
import sys,json,os,subprocess,time
h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent))
from zz_run import run
def save(p,doc):
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2),'utf8')
    os.replace(temp,p)
def rpc(name):
    doc=run('zz',h/(name+'.py'))
    if doc['rc']:raise RuntimeError(doc['stderr'][-1100:])
    save(h/(name+'.result.json'),doc)
    return doc['data']
def finish(name):
    while True:
        note=rpc(name)
        if note['status']=='completed':assert note['passed'];return note
        if note['status'] in ('held','failed','cancelled','stopped'):raise ValueError(note)
        time.sleep(60)
old=h/'previous_pick_stats.result.json'
now=finish('first_pick_stats')
video=rpc('export_pick82')
proc=subprocess.run([sys.executable,'-B','-X','utf8',str(h/'save_pick82_movie.py'),'82','fixed','export_pick82.result.json'],capture_output=True,check=True,encoding='utf8')
film=json.loads(proc.stdout)
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
save(out/'第一抓诊断_1007616.json',dict(current=now,video=film))
while True:
    state=rpc('queue_previous_pick82')
    if state['status']!='occupied':break
    time.sleep(60)
prev=finish('previous_pick_stats')
save(out/'第一抓诊断_1007616.json',dict(current=now,previous=prev,video=film))

