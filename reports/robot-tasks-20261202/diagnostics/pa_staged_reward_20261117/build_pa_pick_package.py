from pathlib import Path
import json
r=Path.cwd()
pick=json.loads((r/'read_pick_formal_dec01_7009.json').read_text(encoding='utf8'))['data']
counter=json.loads((r/'pick_home_tracker_dec01_7009.json').read_text(encoding='utf8'))['data']['source']
helper=pick['helper']
begin=helper.index('    pose = env.cube_a.pose')
end=helper.index('    unsupported =',begin)
helper=helper[:begin]+"""    from pa_pick_home_mesh import mesh_bottom
    bottom = mesh_bottom(env)
    force = env.scene.get_pairwise_contact_forces(env.cube, env.table_scene.table)
"""+helper[end:]
files={'pa_pick_home_mesh.py':(r/'pa_pick_home_mesh.py').read_text(encoding='utf8'),'pick_home_counter.py':counter,'pick_dense_episode.py':pick['dense'],'pick_home_budget.py':helper}
for n,code in files.items(): compile(code,n,'exec')
(r/'pa_pick_payload.json').write_text(json.dumps(files),encoding='ascii')

