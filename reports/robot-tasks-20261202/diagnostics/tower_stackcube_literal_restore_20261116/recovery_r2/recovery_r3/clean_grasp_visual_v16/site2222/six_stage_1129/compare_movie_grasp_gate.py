from pathlib import Path
import json,statistics
b=Path('/data4/py')
f=b/'eval_tower_sixstage_previous_pick82_2222_20261130_r1/artifacts/REPORT.json'
r=json.loads(f.read_bytes())
out=[]
for sc in r['scenes']:
    fc=sc['first_pick_check'];flags=fc['episode_flags']
    for i,held in enumerate(flags['physical_grasp']):
        if held:
            out.append(dict(seed=sc['seed'],lane=i,aligned=flags['aligned'][i],armed=flags['eligible_close'][i],redgrip3=sc['physical_quality']['grasp3_flags'][i][0]))
print(json.dumps(dict(episodes=sum(s['episodes'] for s in r['scenes']),any_held=len(out),held_never_aligned=sum(not x['aligned'] for x in out),held_never_eligible=sum(not x['armed'] for x in out),stable3=sum(x['redgrip3'] for x in out),stable3_never_aligned=sum(x['redgrip3'] and not x['aligned'] for x in out))))
