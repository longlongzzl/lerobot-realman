"""Finish this specific two-arm C753 comparison, preserving both segment histories."""
import json
import os
from pathlib import Path
import time
from compare_rear_sweep import NAMES,compare
from resume_rear_job import GROUP, HERE, queue, read, recover


def publish(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    os.replace(tmp,path)


def finish():
    chosen=NAMES.copy()
    for arm,name in NAMES.items():
        matches=[j for j in queue() if j['id'].startswith(name+'_from_')]
        if len(matches)>1:raise RuntimeError(f'Multiple recovery jobs for {arm}')
        if matches:chosen[arm]=matches[0]['id']
    deadline=time.monotonic()+8*86400
    while time.monotonic()<deadline:
        states={j['id']:j['status'] for j in queue() if j['id'] in chosen.values()}
        for arm,name in list(chosen.items()):
            if states.get(name)=='failed' and name==NAMES[arm]:
                data=recover(arm)
                chosen[arm]=Path(data['root']).name
                publish(HERE/(arm+'_recovery.json'),data)
            elif states.get(name) in ('failed','cancelled','guard_stopped'):
                raise RuntimeError(f'{name} {states[name]}')
        if all((GROUP/name/'MISS_RECOVERY_RESULT.json').is_file() for name in chosen.values()):
            try:result=compare(GROUP,chosen)
            except json.JSONDecodeError:
                time.sleep(2)
                continue
            result['jobs']=chosen
            result['resumed_arms']=[arm for arm in chosen if chosen[arm]!=NAMES[arm]]
            publish(GROUP/'rear_sweep_sources_20261129/PAIRED_EVAL.json',result)
            return
        time.sleep(45)
    raise TimeoutError('Two native jobs did not finish')

if __name__=='__main__':
    finish()
