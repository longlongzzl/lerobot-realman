import json
from pathlib import Path
from statistics import median

base=Path('/home/lpy/claude_exp_queue_20261027')
current='stack_episode_home_train_22_20261126_r1'
previous='stack_grasp_capture_fresh_22_20261125_r1'

def measure(run):
    report=json.loads((base/run/'artifacts/FINAL_EVALUATION.json').read_text())
    vals={}
    for mode in ('normal','empty'):
        rows=[row for row in report['per_seed'] if row['mode']==mode]
        captures=sum(row['counts']['capture_controls'] for row in rows)
        near_mean=sum((row['details']['raw_gripper_mean_in_capture'] or 0)*row['counts']['capture_controls']
                      for row in rows)/captures if captures else None
        vals[mode]=dict(seeds=[row['seed'] for row in rows],capture_controls=captures,
                        avg_raw_command_near=near_mean,median_closest_pad_m=median(
                            distance for row in rows for distance in row['details']['minimum_pad_distance_m']))
    return vals

new=measure(current)
old=measure(previous)
assert all(new[k]['seeds']==old[k]['seeds'] for k in new)
stats=[json.loads(line) for line in (base/current/'health.jsonl').read_text().splitlines() if line]
assert len(stats)==244
print(json.dumps(dict(matched_seeds=True,current=new,previous=old,optimizer_rounds=len(stats),
                      full_updates=sum(row['actual']==row['planned'] for row in stats),
                      fewer_than_half=sum(row['actual']*2<row['planned'] for row in stats))))
