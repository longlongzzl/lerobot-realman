"""Read the fully pinned candidate before a later independent, fresh launch."""
from pathlib import Path
import hashlib,json
base=Path('/data4/py')
work=base/'codex_tower_green_postlift_stack_s1_2222_20261126_r1'
parent=base/'codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1'
load=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=load(work/'LONG_SPEC.json')
row=load(work/'row.json')
pr=load(work/'CPU_READY.json')
accept=load(work/'CPU_RECIPE_ACCEPTANCE.json')
assert accept==pr and sha(work/'CPU_RECIPE_ACCEPTANCE.json')==spec['cpu_recipe_acceptance_sha256']
assert all(sha(work/p)==expected for p,expected in row['transfer_manifest'].items())
assert all(sha(work/p)==expected for p,expected in spec['policy_source'].items())
assert sha(work/'full_task_factory.py')==spec['current_factory_sha256']
assert spec['checkpoint_sha256']==sha(Path(spec['checkpoint']))=='8e9567013e3fe5a62d181503165eba01c898d621b1c252e691c843115fff43fe'
assert pr['initial']['fresh_initializer']['optimizer_states']==pr['initial']['fresh_initializer']['model_step']==0
assert pr['assets']==dict(background_images_dir=40670,table_texture_dir=647)
assert row['reward_version']==spec['reward_version']=='tower_green_postlift_stack_v1'
for k in ('old_Adam_loaded','old_RNG_loaded','old_policy_loaded'):assert not spec[k]
for k in ('TRAIN_ENV.json','TRAIN_CONFIG.json','reference_role_training.py','reference/working_stack_training.py','actor_target_roles.py','actor_release_roles.py','release_history.py'):
    assert (work/k).read_bytes()==(parent/k).read_bytes()
assert spec['new_training_cap']==row['training_steps']==29995008 and row['priority']==90 and row['require_empty_gpu']
with (base/'claude_queue/queue.jsonl').open() as f:
    q=next((x for x in map(json.loads,f) if x['id']==row['id']),{})
print(json.dumps(dict(initial=pr['initial']['fresh_initializer'],assets=pr['assets'],status=q.get('status','staged'),
    measured_resource=row['measured_peak_mib'],pins=len(row['transfer_manifest']),training_budget=row['training_steps'],
    physics_validation=pr['native_green_carry'],reward_version=row['reward_version'],priority=row['priority'])))
