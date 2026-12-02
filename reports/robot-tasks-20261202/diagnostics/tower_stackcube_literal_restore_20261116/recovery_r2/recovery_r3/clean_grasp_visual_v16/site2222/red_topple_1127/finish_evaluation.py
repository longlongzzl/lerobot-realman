"""Verify the completed training job, replay both scene sets and retain the clips."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from zz_run import run

out=Path('D:/codex_project/机器人/outputs/Tower_三木块_红块碰倒惩罚_20261127')
out.mkdir(parents=True,exist_ok=True)


def write(path,data):
    pending=path.with_suffix('.tmp')
    pending.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
    os.replace(pending,path)


def remote(name,save_as=None):
    reply=run('zz',here/(name+'.py'))
    write(here/((save_as or name)+'.result.json'),reply)
    if reply['rc']:
        raise RuntimeError(reply.get('stderr','')[-2000:])
    return reply['data']


def video(group):
    name='export_eval_'+group
    remote(name)
    receipt=name+'.result.json'
    args=[sys.executable,'-B','-X','utf8',str(here/'save_movie.py'),'2441',group,receipt]
    p=subprocess.run(args,check=True,text=True,encoding='utf8',capture_output=True)
    return json.loads(p.stdout)


def replay(group):
    while True:
        record=remote('queue_eval_'+group)
        if record['status'] in ('queued','running','completed'):
            break
        if record['status']!='occupied':
            raise RuntimeError(record)
        time.sleep(60)
    while True:
        state=remote('check_eval_'+group)
        if state['status']=='completed':
            assert state['exit_code']==0 and state['verified'] and state['receipt'] and state['teardown']
            break
        if state['status'] not in ('running','queued','starting'):
            raise RuntimeError(state)
        time.sleep(60)
    score=remote('score_eval_'+group)
    return dict(**score,video=video(group))


def main():
    base=json.loads((here/'audit_baseline.result.json').read_bytes())['data']
    last=None
    while True:
        path=here/'watch_carry_training.result.json'
        if path.is_file():
            info=json.loads(path.read_bytes())['data']
            if time.time()-path.stat().st_mtime>180:
                info=remote('watch_carry_training','finish_watch')
            latest=info.get('latest',{})
            state=(info['status'],info['steps'],latest.get('it'))
            if state!=last:
                write(out/'训练进度.json',dict(job='ours_tower_green_postlift_red_topple_s1_2222_20261127_r1',
                      recorded_unix=time.time(),state=info['status'],gpu=info['gpu'],controls=info['steps'],
                      adam_updates=info['adam'],formal=latest,toppled_after_stable10=info.get('red_toppled_after_stable10'),
                      sampled=info.get('carry_exposure',{}),baseline_fixed=base))
                last=state
            if info['status']=='completed':
                break
            if info['status'] in ('failed','cancelled','stopped'):
                raise RuntimeError(info)
        time.sleep(47)
    training=remote('verify_carry_finished')
    result=dict(controls=training['learner']['step'],adam_updates=training['learner']['adam'],baseline_fixed=base)
    for group in ('fixed','heldout'):
        result[group]=replay(group)
        write(out/'叠放评估.json',result)


if __name__=='__main__':
    main()

