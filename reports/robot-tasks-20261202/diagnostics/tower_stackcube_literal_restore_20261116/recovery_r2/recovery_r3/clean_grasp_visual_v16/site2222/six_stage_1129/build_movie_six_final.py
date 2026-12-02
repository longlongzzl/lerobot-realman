from pathlib import Path
d=Path(__file__).resolve().parent
w='codex_tower_open_plateau_ppo_s1_2222_20261130_r2';j='eval_tower_sixstage_ppo_final_movie_2222_20261201_r1'
t=(d/'queue_first_pick82.py').read_text('utf8').replace('IT=82','IT=2441').replace('codex_tower_six_stage_contact_s1_2222_20261129_r3',w).replace('eval_tower_sixstage_first_pick82_2222_20261130_r1',j)
t=t[:t.index("weights=Path('/data4/py/diag_")]+"""cp=D/'artifacts/native/milestone_2441.pt'
ev=json.loads((D/'artifacts/native/evaluation_2441.json').read_bytes())
assert ev['iteration']==IT and ev['training_model_step']==29995008 and ev['reward_version']=='tower_six_stage_open_plateau_v2'
assert sha(cp)=='8a37f2b066199aa8ce3c2b63f587e850f6b573cb0766b4910279015a2a439f71'
assert ev['model_digest']=='48811d8c8ebf6c2e9c08246a5051ba97170248ed5b25607597ff6100918c21a1'
"""+t[t.index("fixed=training"):];t=t.replace('seeds=fixed[:4]','seeds=fixed[:1]').replace('lane=max(range(32),key=lambda i:rank(scene,i))','lane=0').replace("version='Tower-six-stage-contact-v1'","version='Tower-six-stage-open-plateau-PPO-final'").replace('Frozen first six-stage PPO checkpoint','Frozen final six-stage PPO checkpoint')
compile(t,'stage','exec');(d/'queue_six_final_movie.py').write_text(t,'utf8')
v=(d/'export_pick82.py').read_text().replace('eval_tower_sixstage_first_pick82_2222_20261130_r1',j)
v=v.replace("s=max(r['scenes']", "assert r['model']=='48811d8c8ebf6c2e9c08246a5051ba97170248ed5b25607597ff6100918c21a1' and r['iteration']==2441\ns=max(r['scenes']")
compile(v,'export','exec');(d/'export_six_final_movie.py').write_text(v,'utf8')

