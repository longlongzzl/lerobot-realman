"""Summarize the saved deterministic HOME evaluations for the red-center run."""
from pathlib import Path
import json, time

job='ours_tower_red_center_distance_s1_zz_20261202_r1'
w=Path('/data-training/zz/claude_robot_rl/out')/job
n=w/'artifacts/native'
spec=json.loads((w/'LONG_SPEC.json').read_bytes())
rows=[]
for f in sorted(n.glob('evaluation_*.json')):
    e=json.loads(f.read_bytes())
    if 'reward_version' not in e:
        continue
    assert e['reward_version']==spec['reward_version'] and e['episodes']==256
    p=e['placement_counts']
    q=e['physical_quality_counts']
    carry=[s['physical_quality'].get('clean_carry_xy',{}) for s in e['scenes']]
    def both(key):
        return sum(a[0] and b[1] for s in e['scenes'] for a,b in zip(s['physical_quality']['placement10_flags'],s['physical_quality'][key]))
    rows.append(dict(it=e['iteration'],step=e['training_model_step'],n=e['episodes'],
        red_grip=q['grasp3_counts'][0],red_lift=q['stable_lift4cm10_counts'][0],lower_pose=p['ab_pose_ready_ever'],lower=p['ab_released_stable10'],
        lower_end=p['ab_released_stable_end'],toppled=p['red_toppled_after_stable10'],green_grip=q['grasp3_counts'][1],green_lift=q['stable_lift4cm10_counts'][1],
        green_grip_with_lower=both('grasp3_flags'),green_lift_with_lower=both('stable_lift4cm10_flags'),upper_pose=p['ca_pose_ready_ever'],
        red_ever_above_1cm=sum(flag[0] for s in e['scenes'] for flag in s['physical_quality']['held1cm_ever_flags']),
        red_max_held_bottom_mm=1000*max(x[0] for s in e['scenes'] for x in s['physical_quality']['max_held_bottom_clearance_m']),
        both10=p['both_released_good10'],full=e['success'],seeds=[s['seed'] for s in e['scenes']],
        carry={k:sum(s.get(k,0) for s in carry) for k in (carry[0] if carry else {})}))
h=json.loads((n/'health.jsonl').read_bytes().splitlines()[-1])
q=Path(spec['queue'])
r=next(v for v in map(json.loads,(q/'queue.jsonl').read_bytes().splitlines()) if v['id']==job)
guard=json.loads((w/'GUARD_CLAIM.json').read_bytes())
print(json.dumps(dict(job=job,actual_reward=spec['reward_version'],gpu=r.get('gpu'),status=r['status'],alive=(Path('/proc')/str(guard['pid'])).exists(),checked=time.time(),target=r['training_steps'],
                      it=h['iteration'],steps=h['model_step'],updates=h['Adam_returned'],last_iter_updates=h['actual_updates_this_iteration'],all_evaluations=rows)))
