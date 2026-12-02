from pathlib import Path
import hashlib,json
root=Path('/data4/py')
d=root/'codex_tower_pad_closure_s1_2222_20261201_r3'
proof=json.loads((d/'CPU_READY.json').read_bytes())
row=json.loads((d/'row.json').read_bytes())
names=['literal_two_placements.py','grasp_alignment.py','full_task_factory.py','full_task_contract.py','native_reference_gate.py','action_domain_training_bridge.py']
pins={}
for n in names:
    actual=hashlib.sha256((d/n).read_bytes()).hexdigest()
    assert actual==row['transfer_manifest'][n],n
    pins[n]=actual
queue=list(map(json.loads,(root/'claude_queue/queue.jsonl').read_bytes().splitlines()))
print(json.dumps(dict(pins=pins,pad_geometry=proof['pad_geometry'],stages=proof['six_stage'],default_path=str((root/'codex_tower_current').resolve()),long_in_queue=any(x['id']==row['id'] for x in queue),workdir=str(d),row_id=row['id'])))

