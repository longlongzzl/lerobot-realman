"""Watch the fresh carry learner; preserve a matching model for each placement event."""
import json
from pathlib import Path
import sys
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
from zz_run import run

def check(name,output=None):
    result=run('zz',here/(name+'.py'))
    path=here/((output or name)+'.result.json')
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    deadline=time.monotonic()+20
    while True:
        try:
            temp.replace(path)
            break
        except PermissionError:
            if time.monotonic()>=deadline:
                raise
            time.sleep(.1)
    if result['rc']:raise RuntimeError(result.get('stderr','')[-1300:])
    return result['data']

step=None
previous=None
while True:
    data=check('watch_carry_training')
    event=data.get('latest') or {}
    evaluated=event.get('step')
    if evaluated and evaluated!=step:
        outcome=event['now']
        sampled=data['carry_exposure'].get('counts',{})
        if outcome['lower'] or outcome['upper_pose'] or outcome['full'] or sampled.get('clean_carry'):
            note=check('preserve_carry_weights','checkpoint_'+str(evaluated))
            print(json.dumps(note),flush=True)
            if note['status']=='snapshot_busy':
                time.sleep(3)
                continue
        step=evaluated
    state=(data['status'],bool(data['init']),bool(data['home']),step)
    if state!=previous:
        print(json.dumps(dict(state=state,steps=data['steps'],adam=data['adam'],evaluation=event)),flush=True)
        previous=state
    if data['status'] in ('failed','completed','cancelled','stopped'):break
    time.sleep(47)
