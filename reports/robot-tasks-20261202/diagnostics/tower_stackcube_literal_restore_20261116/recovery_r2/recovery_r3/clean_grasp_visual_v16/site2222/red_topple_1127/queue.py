from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time

WORK = Path('/data4/py/codex_tower_green_postlift_red_topple_s1_2222_20261127_r1')
QUEUE = Path('/data4/py/claude_queue')
JOB = 'ours_tower_green_postlift_red_topple_s1_2222_20261127_r1'
sys.path.insert(0, str(QUEUE))
import ops14c_dispatcher as dispatcher

spec = json.loads((WORK / 'LONG_SPEC.json').read_bytes())
row = json.loads((WORK / 'row.json').read_bytes())
proof = json.loads((WORK / 'CPU_READY.json').read_bytes())
assert proof['phase']['passed'] and proof['transport']['passed'] and proof['repair']['passed']
assert spec['id'] == row['id'] == JOB
assert spec['reward_version'] == row['reward_version'] == 'tower_green_postlift_red_topple_v1'
assert row['priority'] == 90 and row['require_empty_gpu'] and row['parent_checkpoint'] is None
assert row['training_steps'] == 29995008 and row['allowed_gpus'] == [1, 3, 4, 5, 6, 7]
assert spec['old_Adam_loaded'] is False and spec['initial_parent_training_steps'] == 0
assert spec['checkpoint_sha256'] == '8e9567013e3fe5a62d181503165eba01c898d621b1c252e691c843115fff43fe'
assert spec['policy_protocol'] == 'Tower_recorded_release_roles_v1'
assert spec['phase_handoff_actor_input'] == 1 and spec['actor_image_geometry_features'] == 20
assert spec['dispatcher_sha256'] == '8985d05151002d541dda891d84622d144e94f3510c631e04f82d82c2d2e4e26a'
before=(Path('/data4/py/codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1')/'action_domain_training_bridge.py').read_bytes()
assert hashlib.sha256(before).hexdigest()=='466ba97fd657cc70c5b52207bff73fae8a85fbbc8e1e8baaac2bdb55b82fc50b'
assert before.count(b"REWARD='tower_phase_handoff_v1'")==1
after=before.replace(b"REWARD='tower_phase_handoff_v1'",b"REWARD='tower_green_postlift_red_topple_v1'")
assert after==(WORK/'action_domain_training_bridge.py').read_bytes()
bridge_sha=hashlib.sha256(after).hexdigest()
assert spec['policy_source']==row['policy_source']=={'actor_box_routes.py': 'dbab9fbdca0e16656a608d9d24509db6d6067e5d67d00414aecdbd5346d20fc4', 'actor_phase_routes.py': 'cd6a9a99808fc6f3c8b84c8f7f9072138a00e11a0427e0a353132e6bb2ba5f9c', 'action_domain_training_bridge.py': bridge_sha, 'model_runtime.py': 'cb5e3e6c04bea4fe8755ce2e15dcda5db36abb175dc3d4461a545e114bc9d5d5', 'actor_target_roles.py': '7fc52cb1eb71a0d0b31e38cc098216ba6edcb3f15e737cb8caa8426fc8054d31', 'actor_release_roles.py': '54e102341eed2dd20951ec62a0d5eaa0e87747c88cabc60af0446f822d0ff2ae', 'release_history.py': 'b19f071c538e4f4cf0004d5f9a304e15976078afe2593e37fbdaa73b839d804f', 'full_task_factory.py': 'd58b6bb000e563cd47cccb80eab39f83372ad689e9aae9314b1afbd9bc4bafdf'}
assert spec['observed_state_width']==23 and spec['recorded_release_ticks']==10 and proof['release_history']['partial_reset']
assert spec['ppo_gamma']==spec['ppo_gae_lambda']==row['ppo_gamma']==row['ppo_gae_lambda']==.95
assert spec['ppo_reference']==row['ppo_reference']=='original_R3' and proof['reference_ppo']['same_ppo_trainer_entry']
assert proof['release_history']['passed'] and spec['observed_state_width']==23 and spec['recorded_release_ticks']==10
assert proof['native_green_carry']['unexpected']==0 and proof['qualified_carry']['lower_and_release_unchanged']
assert proof['qualified_carry']['source_transport_matches'] and row['upper_clean_carry_from_control']==11
assert proof['red_topple']['passed'] and proof['red_topple']['normalized_penalty']==.25
assert row['red_topple_gate']=='recorded_lower_release10' and row['red_topple_raw']==2
assert dispatcher.verified(row)

status = 'occupied'
picked = None
visible = []
with (QUEUE / 'queue.lock').open('a') as lock, (Path(dispatcher.C['lease_root']) / '.unified_queue_allocation.lock').open('a') as allocation:
    fcntl.flock(lock, fcntl.LOCK_EX)
    fcntl.flock(allocation, fcntl.LOCK_EX)
    queue_file = QUEUE / 'queue.jsonl'
    raw = queue_file.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    own = [item for item in rows if item.get('id') == JOB]
    if own:
        status = own[-1].get('status', 'queued')
        picked = own[-1].get('gpu', own[-1].get('preferred_gpu'))
    elif dispatcher.storage_ok() and shutil.disk_usage(str(WORK)).free > spec['artifact_cap_bytes'] + spec['metadata_cap_bytes']:
        assert not (WORK / 'GUARD_CLAIM.json').exists()
        assert not (QUEUE / (JOB + '.launch.json')).exists()
        for gpu in row['allowed_gpus']:
            query = ['nvidia-smi', '--id=' + str(gpu)]
            values = dispatcher.command(query + ['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits']).split(',')
            uuid, total, used, free, util = [value.strip() for value in values]
            total, used, free, util = map(int, (total, used, free, util))
            if used > 2048 or util > 10 or dispatcher.active_leases(gpu, uuid):
                continue
            if dispatcher.command(query + ['--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                continue
            if not dispatcher.admission(dict(row), gpu, uuid, total, free, [])[0]:
                continue
            visible.append(gpu)
        if visible:
            picked = next((gpu for gpu in visible if gpu != 1), visible[0])
            row.update(preferred_gpu=picked, allowed_gpus=[picked], status='queued', hold_reason='')
            assert raw.endswith(b'\n')
            temp = QUEUE / (JOB + '.enqueue.tmp')
            temp.write_bytes(raw + json.dumps(row, sort_keys=True).encode() + b'\n')
            os.replace(temp, queue_file)
            status = 'queued'

print(json.dumps({'id': JOB, 'result': status, 'priority': 90, 'site': '2222', 'gpu': picked, 'eligible': visible}))

