from pathlib import Path
import json

n=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1/artifacts/native')
ev=json.loads((n/'evaluation_0738.json').read_bytes())
sc=ev['scenes'][0]
overlap=[]
lower_ever_and_end=0
for scene in ev['scenes']:
    q=scene['physical_quality']
    lower_ever_and_end+=sum(bool(left[0] and right[0]) for left,right in zip(q['placement10_flags'],q['placement_end_flags']))
    for lane,(place,lift) in enumerate(zip(q['placement10_flags'],q['stable_lift4cm10_flags'])):
        if place[0] and lift[1]:
            overlap.append(dict(seed=scene['seed'],lane=lane))
print(json.dumps(dict(nkeys=sorted(ev),scene_keys=sorted(sc),physics_keys=sorted(sc['physical_quality']),
                      overlap=overlap,lower_ever_and_end=lower_ever_and_end,files=[f.name for f in sorted(n.iterdir())
                      if '0738' in f.name or f.suffix=='.pt' or f.is_dir()])))
