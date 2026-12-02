import json
from pathlib import Path

q = Path('/myhome/lpy/claude_exp_7001/claude_queue')
rows = list(map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()))
job = next(job for job in ('ours_tower_red_center_distance_s1_7001_20261201_r2','ours_tower_red_center_distance_s1_7001_20261201_r1') if any(r['id']==job for r in rows))
row, = [r for r in rows if r['id']==job]
work = Path(row['workdir'])
native = work/'artifacts/native'
def load(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}
def tail(path, size):
    if not path.is_file():
        return ''
    with path.open('rb') as stream:
        stream.seek(0,2)
        stream.seek(max(0,stream.tell()-size))
        return stream.read().decode(errors='replace')
def latest(path):
    for line in reversed(tail(path,40000).splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {}
health = latest(native/'health.jsonl')
stats = latest(native/'original_stack_stats.jsonl')
guard = load(work/'GUARD_CLAIM.json')
gate = load(native/'NATIVE_REWARD_GATE.json')
init = load(native/'INITIALIZATION.json')
home = load(native/'TRAIN_START_HOME.json')
ready = load(work/'CPU_READY.json')
fresh = ready['initial']['fresh_initializer']
out = {k:row.get(k) for k in ('id','status','gpu','priority','training_steps','reward_version','exit_code')}
out.update(guard=guard, initial_model_step=fresh['model_step'], initial_optimizer_steps=fresh['optimizer_steps'],
           parent=fresh['parent_checkpoint'], actual_reward_version=gate.get('reward_version'),
           native_reward_passed=gate.get('passed'), model_step=health.get('model_step'), optimizer_updates=health.get('Adam_returned'),
           iteration=stats.get('iteration'), result=load(q/(job+'.result.json')),
           runtime_fresh=bool(init and init.get('model_step')==0 and init.get('optimizer_steps')==0 and not init.get('parent_checkpoint')),
           home_checked=bool(home), runtime_pid_live=bool(guard and Path('/proc',str(guard['pid'])).exists()))
if not health:
    out.update(native_log=tail(work/'artifacts/native.log',1300),supervisor=tail(work/'artifacts/supervisor.log',550))
print(json.dumps(out))
