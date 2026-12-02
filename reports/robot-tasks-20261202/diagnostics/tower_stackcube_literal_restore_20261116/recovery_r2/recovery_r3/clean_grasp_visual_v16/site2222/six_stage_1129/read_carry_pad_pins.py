from pathlib import Path
import json,hashlib
base=Path('/data4/py')
d=base/'codex_tower_carry_pad_target_s1_2222_20261201_r1'
meta=json.loads((d/'CPU_READY.json').read_bytes())
row=json.loads((d/'row.json').read_bytes())
keys=['literal_two_placements.py','grasp_alignment.py','full_task_contract.py','action_domain_training_bridge.py','native_reference_gate.py','full_task_factory.py']
pins={k:hashlib.sha256((d/k).read_bytes()).hexdigest() for k in keys}
assert all(row['transfer_manifest'][k]==v for k,v in pins.items())
tests=meta['six_stage']
assert tests['passed'] and tests['wrist_turn'] and tests['lost_support_cancels_release']
print(json.dumps(dict(id=row['id'],task_version=row['task_version'],directory=str(d),pins=pins,stage_tests=tests,ppo=meta['ppo_numerics']['passed'],prior_selected=str((base/'codex_tower_current').resolve()),in_long_queue=any(q['id']==row['id'] for q in map(json.loads,(base/'claude_queue/queue.jsonl').read_bytes().splitlines())))))

