from pathlib import Path
import json
r=Path.cwd()
p=r.parents[1]/'CURRENT_PA_TRAINING.json'
old=json.loads(p.read_text(encoding='utf8'))
new=json.loads((r/'poll_pa_pickhome_main_22.json').read_text(encoding='utf8'))['data']
assert new['status']=='running' and new['init']['from_scratch'] and new['health']['actor_updates']>0
if old['id']!=new['id']:
    state=dict(host='22',gpu=new['gpu'],id=new['id'],root='/home/lpy/claude_exp/'+new['id'],
               total_training_steps=new['budget']['training_cap'],closed_start_fraction=.2,
               require_empty_gpu=True,resumed_steps=0,initialization='scratch',
               status_script=str(r/'poll_pa_pickhome_main.py'),acquisition_reward='CP2262 v8',
               home_recipe='ours_pick_liftshare_physical_home_scratch_7009_20261201_r1',
               concurrent_acquisition_control=old)
    tmp=p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(p)
print(new['id'])

