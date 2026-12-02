"""Read the native training receipts and the latest completed fixed-seed evaluation."""
import json
from pathlib import Path


base = Path('/data4/py')
work = base / 'codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1'
job = 'ours_tower_released_stack_roles_ref095_s1_2222_20261126_r1'
native = work / 'artifacts/native'


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def tail(path, limit):
    if not path.is_file():
        return b''
    with path.open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - limit))
        return stream.read()


def last_record(path):
    data = tail(path, 65536)
    for line in reversed(data.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


with (base / 'claude_queue/queue.jsonl').open() as stream:
    row = next((r for line in stream if (r := json.loads(line)).get('id') == job), {})
health = last_record(native / 'health.jsonl')
gate = last_record(native / 'RELEASE_EXPOSURE.jsonl')
evaluation = max(native.glob('evaluation_*.json'), default=None)
e = read(evaluation) if evaluation else {}
overlaps = {}
if e:
    for key in ('grasp3_flags', 'stable_lift4cm10_flags', 'placement_end_flags'):
        block = 0 if key == 'placement_end_flags' else 1
        overlaps[key] = sum(a[0] and b[block] for s in e['scenes'] for a, b in
                            zip(s['physical_quality']['placement10_flags'], s['physical_quality'][key]))
print(json.dumps(dict(same_episode=overlaps,
    status=row.get('status', 'staged'), gpu=row.get('gpu'), exit_code=row.get('exit_code'),
    reason=row.get('reason'), guard=read(work / 'GUARD_CLAIM.json'),
    initial=read(native / 'INITIALIZATION.json'), home=read(native / 'TRAIN_START_HOME.json'),
    iteration=health.get('iteration'), steps=health.get('model_step'), adam=health.get('Adam_returned'),
    stage_counts=gate, last_eval=dict(step=e.get('training_model_step'), episodes=e.get('episodes'),
        tower=e.get('success'), quality=e.get('physical_quality_counts'),
        placement=e.get('placement_counts')) if e else None,
    log=tail(work / 'artifacts/native.log', 700).decode(errors='replace'),
)))
