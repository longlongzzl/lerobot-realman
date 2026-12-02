import json,os,sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,'D:/codex_project/机器人/diagnostics/stack_deploy_20261031')
from remote import run
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标')
def save(p,data):
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    os.replace(temp,p)
def rpc(name):
    rec=run('22',here/(name+'.py'))
    if rec['rc']:raise RuntimeError(rec['stderr'][-1200:])
    save(here/(name+'.result.json'),rec)
    return rec['data']
def main():
    last=0
    while True:
        try:
            state=rpc('read_carry_train22')
            save(out/'训练进度.json',dict(state,checked_at=time.time()))
            ev=state.get('latest',{})
            if last<ev.get('it',0):
                rec=rpc('preserve_carry_train22')
                if rec['status']!='snapshot_busy':last=ev['it']
                print(json.dumps(dict(ev=ev,preservation=rec['status'])),flush=True)
            if state['status']=='completed':
                save(out/'训练验收.json',rpc('verify_carry_train22'))
                return
            if state['status'] in ('held','failed','cancelled','stopped'):
                print(json.dumps(state,ensure_ascii=False),flush=True)
                return
        except Exception as exc:
            print(str(exc)[-1500:],flush=True)
        time.sleep(60)
if __name__=='__main__':main()

