import json
from pathlib import Path
workdirs={'ours_tower_carry_gradient_s1_7009_20261122': '/myhome/lpy/claude_exp_queue_20261027/ours_tower_carry_gradient_s1_7009_20261122', 'ours_tower_jaw_history_s1_7009_20261123': '/myhome/lpy/claude_exp_queue_20261027/ours_tower_jaw_history_s1_7009_20261123', 'ours_tower_camera_jaw_explore_s1_7009_20261123': '/myhome/lpy/claude_exp_queue_20261027/ours_tower_camera_jaw_explore_s1_7009_20261123'}
runs={}
for name,place in workdirs.items():
    work=Path(place)
    native=work/'artifacts/native'
    hist=[]
    for path in sorted(native.glob('evaluation_*.json')):
        ev=json.loads(path.read_bytes())
        q=ev['physical_quality_counts']
        p=ev['placement_counts']
        scenes=[s['physical_quality'] for s in ev['scenes']]
        assert ev['episodes']==sum(int(s['episodes']) for s in ev['scenes'])
        def joint(key):
            return sum(placed[0] and event[1] for s in scenes for placed,event in zip(s['placement10_flags'],s[key]))
        hist.append(dict(it=ev['iteration'],step=ev['training_model_step'],episodes=ev['episodes'],model=ev['model_digest'],
            lower=p['ab_released_stable10'],upper10=p['both_released_good10'],full=ev['success'],
            green_grip=q['grasp3_counts'][1],green_lift=q['stable_lift4cm10_counts'][1],
            lower_green_grip=joint('grasp3_flags'),lower_green_lift=joint('stable_lift4cm10_flags'),
            milestone=(native/('milestone_%04d.pt'%ev['iteration'])).is_file()))
    health=json.loads((native/'health.jsonl').read_bytes().splitlines()[-1])
    runs[name]=dict(history=hist,steps=health.get('model_step'),adam=health.get('Adam_returned'),native_result=(native/'TRAINING_RESULT.json').is_file())
print(json.dumps(runs))
