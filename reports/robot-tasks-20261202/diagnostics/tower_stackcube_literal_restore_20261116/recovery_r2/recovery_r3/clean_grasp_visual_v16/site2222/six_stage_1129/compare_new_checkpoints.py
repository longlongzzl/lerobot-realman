from pathlib import Path
import json,statistics
base=Path('/data4/py')
def read(job):
    a=base/job/'artifacts'
    receipt=json.loads((a/'EVALUATION_RECEIPT.json').read_bytes())
    assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0
    return json.loads((a/'REPORT.json').read_bytes())['scenes']
left=read('eval_tower_sixstage_first_pick82_2222_20261130_r1')[:2]
right=read('eval_tower_sixstage_pick_cp0164_2222_20261130_r1')
assert [s['seed'] for s in left]==[s['seed'] for s in right]
def summary(ss):
    a=[x['first_pick_check'] for x in ss]
    return dict(episodes=sum(q['episodes'] for q in ss),nearest_height=statistics.median(v for q in a for v in q['nearest_z']),
        open_at_nearest=statistics.median(v for q in a for v in q['opening_at_nearest']),
        counts={k:sum(sum(q['episode_flags'][k]) for q in a) for k in a[0]['episode_flags']})
print(json.dumps(dict(equal_initial_pixels=sum(x==y for a,b in zip(left,right) for x,y in zip(a['first_rgb_sha256'],b['first_rgb_sha256'])),first=summary(left),second=summary(right))))

