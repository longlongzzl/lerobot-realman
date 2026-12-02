import base64,json,subprocess,time
from pathlib import Path
q=Path('/data4/py/claude_queue')
w=Path('/data4/py/codex_tower_open_plateau_ppo_s1_2222_20261130_r2')
job=json.loads((w/'LONG_SPEC.json').read_bytes())['id'];n=w/'artifacts/native'
def latest(p):
    if not p.is_file():return {}
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-18000))
        for l in reversed(f.read().splitlines()):
            try:return json.loads(l)
            except ValueError:continue
    return {}
def read(p):return json.loads(p.read_bytes()) if p.is_file() else {}
def tail(p):
    if not p.is_file():return ''
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-550));return f.read().decode(errors='replace')
start=time.monotonic()
while True:
    rows=[json.loads(l) for l in (q/'queue.jsonl').read_bytes().splitlines() if l.strip()]
    r=next(x for x in rows if x['id']==job);h=latest(n/'health.jsonl')
    if h.get('Adam_returned',0)>0 or r['status'] in ('failed','held','completed') or time.monotonic()-start>=148:break
    time.sleep(5)
p=latest(n/'original_stack_stats.jsonl')
print(json.dumps(dict(status=r['status'],gpu=r.get('gpu'),steps=h.get('model_step'),adam=h.get('Adam_returned'),own_guard=read(w/'GUARD_CLAIM.json'),native_fields={k:p.get(k) for k in ('iteration','terminated_count','timeout_only_count','rollout_value_absmax','grad_actor','grad_critic')},setup=tail(w/'artifacts/native.log'),why=tail(w/'artifacts/supervisor.log'),active=[(v.get('gpu'),v.get('id','')[:65]) for v in rows if v.get('status') in ('running','starting')],queue_events=tail(q/'events.jsonl'),ops_events=tail(q/'ops14c_events.jsonl'),checked_at=time.time())))

