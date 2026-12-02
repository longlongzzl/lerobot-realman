"""Release only this Drawer continuation when the source finishes its last round."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

root=Path(__file__).resolve().parent
out=root.parent
queue=out/'dispatcher_ops16'
sys.path.insert(0,str(queue))
import unified_dispatcher as dispatcher
contract=json.loads((root/'RUN_CONTRACT.json').read_text())
parent=out/contract['parent_job']
reason='waiting_for_drawer_round_640_final_weights'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,data):
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('wb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def inspect_parent():
    rows=[json.loads(l) for l in (queue/'queue.jsonl').read_text().splitlines() if l.strip()]
    jobs={r['id']:r for r in rows}
    own=jobs[root.name]
    if own.get('hold_reason')!=reason or own['status']!='queued':
        return 'stop'
    state=jobs[parent.name]['status']
    if state in ('failed','blocked','cancelled'):
        atomic(root/'PARENT_WAIT_STATUS.json',json.dumps(dict(parent=parent.name,status=state)).encode())
    if state!='completed' or not (parent/'COMPLETED.json').is_file():
        return 'wait'
    return 'ready'
def release():
    rows_path=queue/'queue.jsonl'
    source=parent/'runs/fresh_clean_drawer_714302/final_ckpt.pt'
    complete=json.loads((parent/'COMPLETED.json').read_text())
    health=json.loads((parent/'health.jsonl').read_text().splitlines()[-1])
    assert health['iteration']==640 and health['training_steps']==13107200
    assert source.is_file() and source.stat().st_mtime<=complete['time']+1
    dst=Path(contract['checkpoint'])
    assert dst==root/'parent_final.pt'
    tmp=dst.with_suffix('.part')
    shutil.copyfile(source,tmp)
    sha=digest(source)
    assert digest(tmp)==sha
    tmp.replace(dst)
    note=dict(source=str(source),sha256=sha,iteration=640,training_steps=health['training_steps'],
              optimizer_restored=False,at=time.time())
    atomic(root/'PARENT_BOUND.json',json.dumps(note,indent=2).encode())
    with (queue/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if inspect_parent()!='ready':return
        raw=rows_path.read_bytes().splitlines(keepends=True)
        idx,=[i for i,l in enumerate(raw) if l.strip() and json.loads(l)['id']==root.name]
        row=json.loads(raw[idx]);assert dispatcher.verified(row)
        row['transfer_manifest'].update({'parent_final.pt':sha,'PARENT_BOUND.json':digest(root/'PARENT_BOUND.json')})
        assert dispatcher.verified(row)
        row['hold_reason']=''
        raw[idx]=json.dumps(row).encode()+b'\n'
        atomic(rows_path,b''.join(raw))
    print('RELEASED',sha,flush=True)

if __name__=='__main__':
    with (root/'parent_wait.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('WAITING',parent.name,flush=True)
        while True:
            try:
                state=inspect_parent()
                if state=='stop':break
                if state=='ready':
                    release()
                    break
            except (OSError,ValueError) as exc:
                print('RETRY',str(exc),flush=True)
            time.sleep(45)
