from pathlib import Path
import json
b=Path('/data4/py')
jobs=dict(early='eval_tower_sixstage_pick_cp0164_2222_20261130_r1',old='eval_tower_sixstage_previous_pick82_2222_20261130_r1',final='eval_tower_sixstage_ppo_final_movie_2222_20261201_r1')
out={}
for tag,j in jobs.items():
    f=b/j/'artifacts/REPORT.json'
    if not f.is_file():continue
    doc=json.loads(f.read_bytes());s=next(sc for sc in doc['scenes'] if sc['seed']==30001);fc=s['first_pick_check'];i=0
    out[tag]={'episode':{k:v[i] for k,v in fc['episode_flags'].items()},'nearest':{k:fc[k][i] for k in ('nearest_xy','nearest_z','opening_at_nearest')},'selected_lane':s['lane'],'sha':s['clip_sha256'],'first':{k:v[i] for k,v in s['first_ticks'].items() if 'red' in k},'model':doc['model']}
print(json.dumps(out))
