import json,time
from pathlib import Path
w=Path('/home/lpy/claude_exp/ours_tower_carry_pad_target_s1_22_20261201_r1')
n=w/'artifacts/native'
q=Path('/home/lpy/claude_exp_queue_20261027/claude_queue')
def latest(path):
    if not path.exists():return {}
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-12000))
        for line in reversed(f.read().splitlines()):
            try:return json.loads(line)
            except ValueError:pass
    return {}
def tail(path,chars=350):
    if not path.exists():return ''
    with path.open('rb') as f:f.seek(max(0,path.stat().st_size-chars));return f.read().decode(errors='replace')[-chars:]
start=time.monotonic()
while True:
    row=next(x for x in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if x['id']==w.name)
    h=latest(n/'health.jsonl');expo=latest(n/'SIX_STAGE_EXPOSURE.jsonl')
    if expo or row['status'] not in ('running','starting','queued') or time.monotonic()-start>=45:break
    time.sleep(3)
print(json.dumps(dict(status=row['status'],steps=h.get('model_step',0),adam=h.get('Adam_returned',0),exposure=expo,log=tail(w/'artifacts/native.log'),supervisor=tail(w/'artifacts/supervisor.log'))))

