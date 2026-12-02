"""Read archive hashes, learner updates and real upper-state exposure from equal-step HOME evaluations."""
from pathlib import Path
import json

base=Path('/data4/py')
suffix='green_postlift_red_topple_s1_2222_20261127_r1'
work=base/('codex_tower_'+suffix)
native=work/'artifacts/native'
reference=base/'codex_tower_green_postlift_stack_s1_2222_20261126_r1/artifacts/native'
job='ours_tower_'+suffix
def load(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}
def latest(path):
    if not path.is_file():return {}
    with path.open('rb') as f:
        f.seek(0,2);f.seek(max(0,f.tell()-120000))
        for l in reversed(f.read().splitlines()):
            try:return json.loads(l)
            except ValueError:continue
    return {}
def score(result):
    p=result['placement_counts'];q=result['physical_quality_counts']
    def with_lower(key):
        return sum(lower[0] and event[1] for scene in result['scenes']
                   for lower,event in zip(scene['physical_quality']['placement10_flags'],scene['physical_quality'][key]))
    return dict(red_grip=q['grasp3_counts'][0],red_lift=q['stable_lift4cm10_counts'][0],
                lower=p['ab_released_stable10'],lower_end=p['ab_released_stable_end'],green_grip=q['grasp3_counts'][1],
                green_lift=q['stable_lift4cm10_counts'][1],upper_pose=p['ca_pose_ready_ever'],upper_load=p['ca_support_force_seen'],
                lower_with_green_grip=with_lower('grasp3_flags'),lower_with_green_lift=with_lower('stable_lift4cm10_flags'),
                both10=p['both_released_good10'],full=result['success'])
with (base/'claude_queue/queue.jsonl').open() as f:
    row=next((x for x in map(json.loads,f) if x['id']==job),{})
guard=load(work/'GUARD_CLAIM.json')
init=load(native/'INITIALIZATION.json')
start=load(native/'TRAIN_START_HOME.json')
health=latest(native/'health.jsonl')
gate=load(native/'NATIVE_REWARD_GATE.json')
out=dict(status=row.get('status','staged'),gpu=row.get('gpu'),rc=row.get('exit_code'),guard=guard,
         init=init,home=start,steps=health.get('model_step',0),adam=health.get('Adam_returned',0),
         carry_exposure=latest(native/'UPPER_TRAINING_EXPOSURE.jsonl'),
         native_reward=dict(passed=gate.get('passed'),version=gate.get('reward_version'),max_error=gate.get('reward_max_abs_error')))
events=sorted(native.glob('evaluation_*.json'))
if events:
    result=load(events[-1]);prev=load(reference/events[-1].name)
    assert result['reward_version']=='tower_green_postlift_red_topple_v1'
    assert prev['reward_version']=='tower_green_postlift_stack_v1'
    assert result['episodes']==prev['episodes']==256 and result['training_model_step']==prev['training_model_step']
    assert [s['seed'] for s in result['scenes']]==[s['seed'] for s in prev['scenes']]
    out['red_toppled_after_stable10']=result['placement_counts']['red_toppled_after_stable10']
    out['latest']=dict(step=result['training_model_step'],it=result['iteration'],episodes=256,now=score(result),previous=score(prev),
        same_tensors=result['model_digest']==prev['model_digest'],optimizer_updates=[prev['optimizer_steps'],result['optimizer_steps']])
if out['status'] in ('failed','cancelled','stopped'):
    name=work/'artifacts/native.log'
    if name.exists():
        with name.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-2300));out['log']=f.read().decode(errors='replace')
print(json.dumps(out))
