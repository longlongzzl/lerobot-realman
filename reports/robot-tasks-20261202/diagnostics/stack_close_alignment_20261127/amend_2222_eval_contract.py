from pathlib import Path
import fcntl
import importlib.util
import json
import sys
q=Path('/data4/py/claude_queue')
sys.path.insert(0,str(q))
ident='eval_stack_close_alignment_2222_20261127_r1'
path=q/'queue.jsonl'
with (q/'queue.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    row=next(x for x in rows if x['id']==ident)
    assert row['status']=='queued' and not (q/(ident+'.launch.json')).exists()
    row['queue_root']=str(q)
    from short_eval_dispatch import validate_row
    assert not validate_row(row),validate_row(row)
    part=q/(ident+'.contract.tmp')
    part.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    part.replace(path)
print(json.dumps(dict(id=ident,queue_root=str(q),status='queued')))
