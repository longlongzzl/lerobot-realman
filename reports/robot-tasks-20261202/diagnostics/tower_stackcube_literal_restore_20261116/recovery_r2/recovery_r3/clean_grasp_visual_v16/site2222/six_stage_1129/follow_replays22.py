"""Collect a representative progress milestone and both final HOME evaluation sets."""
from pathlib import Path
import json,hashlib,base64,os,subprocess,sys,time
d=Path(__file__).resolve().parent
sys.path.insert(0,'D:/codex_project/机器人/diagnostics/stack_deploy_20261031')
from remote import run
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129')
def save(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),'utf8')
    os.replace(tmp,path)
def remote(f):
    ans=run('22',d/(f+'.py'))
    if ans['rc']:raise RuntimeError(ans.get('stderr','')[-1200:])
    return ans['data']
def evaluate(it,group):
    name='eval22_%04d_%s'%(it,group)
    subprocess.run([sys.executable,'-B',str(d/'build_contact_replay22.py'),str(it),group],check=True)
    reader='collect22_%04d_%s'%(it,group)
    (d/(reader+'.py')).write_text('IT=%r;GROUP=%r\n'%(it,group)+(d/'collect_replay22.txt').read_text('utf8'),'utf8')
    while True:
        state=remote(reader)
        if state['status']=='not_queued':
            remote(name)
        if state['status']=='completed':break
        if state['status'] in ('failed','held','cancelled','stopped'):raise ValueError(state)
        time.sleep(60)
    clip=state['video'];raw=base64.b64decode(clip.pop('media'),validate=True)
    assert hashlib.sha256(raw).hexdigest()==clip['sha']
    p=out/('Tower_HOME_%d_%s_%d_lane%02d.mp4'%(it*12288,group,clip['seed'],clip['lane']))
    if p.is_file():assert p.read_bytes()==raw
    else:p.write_bytes(raw)
    import cv2
    cap=cv2.VideoCapture(str(p));frames=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape==(128,128,3)
        frames+=1
    cap.release();assert frames==clip['frames']>0
    clip['path']=str(p)
    save(out/('HOME评估_%d_%s.json'%(it*12288,group)),state)
    print(json.dumps(dict(iteration=it,group=group,counts=state['counters'])),flush=True)
def main():
    progress_done=False
    while True:
        s=json.loads((out/'训练进度.json').read_bytes())
        if s.get('status') in ('failed','cancelled','held','stopped'):
            print('Training stopped',s['status'],flush=True);return
        if s.get('status')=='completed' and (out/'训练验收.json').is_file():
            for group in ('fixed','heldout'):
                if not (out/('HOME评估_29995008_'+group+'.json')).is_file():evaluate(2441,group)
            return
        if not progress_done and (d/'preserve22.result.json').exists():
            note=json.loads((d/'preserve22.result.json').read_bytes())['data']
            if note.get('status')=='verified' and note.get('iteration',2441)<2441 and note.get('lower',note.get('lower10',0))>=8:
                evaluate(note['iteration'],'fixed');progress_done=True
        time.sleep(60)
if __name__=='__main__':
    while True:
        try:main();break
        except (ValueError,AssertionError) as err:
            print(repr(err),flush=True);raise
        except Exception as err:
            print(repr(err),flush=True);time.sleep(60)

