"""Submit once on an idle card, track actual learner counters and save milestone evidence."""
import json,os,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from zz_run import run
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
out.mkdir(exist_ok=True,parents=True)
def save(path,data):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    os.replace(temp,path)
def rpc(name):
    reply=run('zz',here/(name+'.py'))
    save(here/(name+'.result.json'),reply)
    if reply['rc']:raise RuntimeError(reply.get('stderr','')[-1700:])
    return reply['data']
def main():
    while True:
        state=rpc('queue')
        status=state['result']
        if status!='occupied':
            break
        save(out/'训练进度.json',dict(status='waiting_for_empty_training_gpu',site='2222',priority=90,checked_at=time.time(),steps=0,adam=0))
        time.sleep(60)
    print(json.dumps(state),flush=True)
    previous=0
    while True:
        info=rpc('read_training')
        save(out/'训练进度.json',dict(**info,checked_at=time.time()))
        ev=info.get('latest',{})
        if ev.get('it',0)>previous:
            note=rpc('preserve_training')
            if note['status']!='snapshot_busy':
                previous=ev['it']
            print(json.dumps(dict(evaluation=ev,note=note['status'])),flush=True)
        if info['status'] in ('failed','held','cancelled','stopped'):
            raise RuntimeError(info)
        if info['status']=='completed':
            result=rpc('verify_training')
            save(out/'训练验收.json',result)
            break
        time.sleep(50)
if __name__=='__main__':
    main()

