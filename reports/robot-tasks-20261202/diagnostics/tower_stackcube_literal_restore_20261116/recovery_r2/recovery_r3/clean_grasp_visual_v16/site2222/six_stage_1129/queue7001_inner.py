from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time

WORK = Path('/myhome/lpy/claude_exp_7001/ours_tower_open_plateau_s1_7001_20261130_r1')
QUEUE = Path('/myhome/lpy/claude_exp_7001/claude_queue')
JOB = 'ours_tower_open_plateau_s1_7001_20261130_r1'
sys.path.insert(0, str(QUEUE))
import unified_dispatcher as dispatcher

spec = json.loads((WORK / 'LONG_SPEC.json').read_bytes())
row = json.loads((WORK / 'row.json').read_bytes())
proof = json.loads((WORK / 'CPU_READY.json').read_bytes())
assert proof['phase']['passed'] and proof['six_stage']['passed']
assert spec['id'] == row['id'] == JOB
assert spec['reward_version'] == row['reward_version'] == 'tower_six_stage_open_plateau_v2'
assert row['priority'] == 90 and row['require_empty_gpu'] and row['parent_checkpoint'] is None
assert row['training_steps'] == 29995008 and row['allowed_gpus'] == [2, 3]
assert spec['old_Adam_loaded'] is False and spec['initial_parent_training_steps'] == 0
assert spec['checkpoint_sha256'] == '8e9567013e3fe5a62d181503165eba01c898d621b1c252e691c843115fff43fe'
assert spec['policy_protocol'] == 'Tower_recorded_release_roles_v1'
assert spec['phase_handoff_actor_input'] == 1 and spec['actor_image_geometry_features'] == 20
assert spec['dispatcher_sha256'] == '269c15927e68381d25a032c902d35d748abf356b6d8c1fdef3cc978f99a719e1'
bridge_sha='404aab702f0b62cff5cfc3c470f0be2ed0c42636ae7254747a3f295a54773228'
assert all(hashlib.sha256((WORK/k).read_bytes()).hexdigest()==v for k,v in spec['policy_source'].items())
assert spec['policy_source']==row['policy_source']=={'actor_box_routes.py': 'dbab9fbdca0e16656a608d9d24509db6d6067e5d67d00414aecdbd5346d20fc4', 'actor_phase_routes.py': 'cd6a9a99808fc6f3c8b84c8f7f9072138a00e11a0427e0a353132e6bb2ba5f9c', 'action_domain_training_bridge.py': bridge_sha, 'model_runtime.py': 'cb5e3e6c04bea4fe8755ce2e15dcda5db36abb175dc3d4461a545e114bc9d5d5', 'actor_target_roles.py': '7fc52cb1eb71a0d0b31e38cc098216ba6edcb3f15e737cb8caa8426fc8054d31', 'actor_release_roles.py': '54e102341eed2dd20951ec62a0d5eaa0e87747c88cabc60af0446f822d0ff2ae', 'release_history.py': 'b19f071c538e4f4cf0004d5f9a304e15976078afe2593e37fbdaa73b839d804f', 'full_task_factory.py': 'f0060e0fb1c975a8f2f89a593fbae5180514d89207f3f04db80c0a12d7e0b3a6'}
assert spec['observed_state_width']==23 and spec['recorded_release_ticks']==10 and proof['release_history']['partial_reset']
assert spec['ppo_gamma']==spec['ppo_gae_lambda']==row['ppo_gamma']==row['ppo_gae_lambda']==.95
assert spec['ppo_reference']==row['ppo_reference']=='original_R3' and proof['reference_ppo']['same_ppo_trainer_entry']
assert proof['release_history']['passed'] and spec['observed_state_width']==23 and spec['recorded_release_ticks']==10
assert proof['six_stage']['stages']==[1,2,3,4,5,6] and proof['six_stage']['pregrasp_wrong_contact_penalized']
assert row['red_topple_gate']=='ordered_lower_release10' and row['wrong_contact_raw']==2.
assert proof['open_plateau']['equal_above_threshold'] and proof['open_plateau']['premature_closure_debits'] and spec['centered_open_flight'] and row['approach_open_saturation']==.70
assert dispatcher.verified(row)

import subprocess
w=WORK;q=QUEUE;job=JOB;d=dispatcher;s=spec;r=row;site='7001';reserve_video=False
status='occupied';picked=None;visible=[]
with (q/'queue.lock').open('a') as ql,(Path(d.C['lease_root'])/'.unified_queue_allocation.lock').open('a') as al:
    fcntl.flock(ql,fcntl.LOCK_EX);fcntl.flock(al,fcntl.LOCK_EX)
    path=q/'queue.jsonl';raw=path.read_bytes();rows=[json.loads(l) for l in raw.splitlines()]
    own=[j for j in rows if j['id']==job]
    if own:status=own[-1]['status'];picked=own[-1].get('gpu',own[-1].get('preferred_gpu'))
    elif d.storage_ok() and shutil.disk_usage(str(w)).free>s['artifact_cap_bytes']+s['metadata_cap_bytes']:
        assert not (w/'GUARD_CLAIM.json').exists() and not (q/(job+'.launch.json')).exists()
        protected={g for j in rows if j.get('status')=='queued' and 'eval_tower_v17_cp' in j['id'] for g in j.get('allowed_gpus',[])}
        history=json.loads((q/'idle_samples.json').read_bytes()) if site=='zz' else {}
        for g,expected in zip(s['allowed_gpus'],s['allowed_gpu_uuids']):
            if g in protected:continue
            if any(j.get('status') in ('queued','starting','running') and j.get('allowed_gpus')==[g] for j in rows):continue
            cmd=['nvidia-smi','--id='+str(g)]
            a=subprocess.check_output(cmd+['--query-gpu=uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],universal_newlines=True)
            uid,total,used,free,util=[x.strip() for x in a.split(',')];total,used,free,util=map(int,(total,used,free,util))
            assert uid==expected
            if used>2048 or util>10 or d.active_leases(g,uid):continue
            if subprocess.check_output(cmd+['--query-compute-apps=pid','--format=csv,noheader,nounits'],universal_newlines=True).strip():continue
            if site=='zz':
                hist=history.get(str(g),[])[-3:]
                if len(hist)!=3 or time.time()-hist[-1]['time']>65 or hist[-1]['time']-hist[0]['time']<40:continue
                if any(t['used_mib']>2048 or t['util']>10 for t in hist):continue
            trial=dict(r)
            if not d.admission(trial,g,uid,total,free,[])[0]:continue
            if site=='zz' and trial.get('a6_card_class')!='empty':continue
            visible.append(g)
        if len(visible)>int(reserve_video):
            picked=visible[-1] if reserve_video else visible[0]
            assert raw.endswith(b'\n')
            r.update(preferred_gpu=picked,allowed_gpus=[picked])
            t=q/(job+'.incoming');t.write_bytes(raw+json.dumps(r).encode()+b'\n');os.replace(str(t),str(path));status='queued'
print(json.dumps(dict(id=job,result=status,priority=90,site=site,gpu=picked,eligible=visible)))
