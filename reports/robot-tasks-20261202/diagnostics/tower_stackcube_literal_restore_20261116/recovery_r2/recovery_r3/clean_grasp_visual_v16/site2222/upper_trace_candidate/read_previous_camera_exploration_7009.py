"""Read the completed camera-conditional jaw-exploration run and its fixed-seed evaluations."""
import json
from pathlib import Path

name='ours_tower_camera_jaw_explore_s1_7009_20261123'
base=Path('/myhome/lpy/claude_exp_queue_20261027')
work=base/name
native=work/'artifacts/native'
with (base/'claude_queue/queue.jsonl').open() as stream:
    rows=[r for r in map(json.loads,stream) if r['id']==name]
status=rows[-1]
hist=[]
for path in sorted(native.glob('evaluation_*.json')):
    ev=json.loads(path.read_bytes())
    assert len(ev['scenes'])==8 and ev['episodes']==256
    scenes=[s['physical_quality'] for s in ev['scenes']]
    def joint(key):
        return sum(a[0] and b[1] for s in scenes for a,b in zip(s['placement10_flags'],s[key]))
    hist.append(dict(it=ev['iteration'],steps=ev['training_model_step'],lower=ev['placement_counts']['ab_released_stable10'],
        grip=ev['physical_quality_counts']['grasp3_counts'],lift=ev['physical_quality_counts']['stable_lift4cm10_counts'],
        lower_green_grip=joint('grasp3_flags'),lower_green_lift=joint('stable_lift4cm10_flags'),
        upper=ev['placement_counts']['both_released_good10'],tower=ev['success'],model=ev['model_digest']))
def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
health=json.loads((native/'health.jsonl').read_bytes().splitlines()[-1])
binding=read(native/'POLICY_ACTION_DOMAIN_NATIVE_BINDING.json')
train=read(work/'TRAIN_CONFIG.json').get('trainer_args',{})
print(json.dumps(dict(status=status.get('status'),rc=status.get('exit_code'),result=(native/'TRAINING_RESULT.json').is_file(),
    rollout=health['model_step'],actual_updates=health['Adam_returned'],history=hist,
    setup={k:binding.get(k) for k in ('passed','policy_protocol','observed_jaw_window_factor','private_or_phase_as_actor_input','gripper_std_floor')},
    config={k:train.get(k) for k in ('gamma','gae_lambda','num_steps','num_envs','num_minibatches','update_epochs')})))
