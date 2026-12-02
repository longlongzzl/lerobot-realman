from pathlib import Path

here=Path(__file__).resolve().parent
site=here.parents[1]
header=(site/'independent_credit_formal_entry.py').read_text('utf8').split('def rank(scene,lane):')[0]
existing=(here/'held_target_response_body.py').read_text('utf8')
rng=existing[existing.index('def rng_state():'):existing.index('def rollout(')]
main=existing[existing.index('env=make_env()'):]
main=main.replace('for sign in (-1,1):','for assist in (False,True):').replace('rollout(env,net,seed,sign)','rollout(env,net,seed,assist)')
main=main.replace("for s in report['scenes'])==256","for s in report['scenes'])==512")
native=header+rng+(here/'vertical_carry_probe_body.py').read_text('utf8')+'\n'+main
compile(native,'diagnostic_vertical_carry','exec')
source=(here/'queue_held_target_response.py').read_text('utf8')
source=source.replace('diag_tower_held_goal_response_1640_2222_20261126','diag_tower_vertical_carry_1640_2222_20261126_r2')
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
source=source.replace("recipe.update(seeds=[30001,30002,30003,30004],target_translation_m=.03,conditions=[-1,1])",
    "recipe.update(seeds=src['evaluation_seeds'],minimum_transit_margin_m=.012,maximum_increment_m=.005,conditions=['native','height_only'])")
source=source.replace("evaluation_episodes=256","evaluation_episodes=512")
a=source.index("method='")
b=source.index("',seed=30001",a)
source=source[:a]+"method='Paired original and vertical-assistance diagnostics from HOME using frozen PPO. After an ordered green lift, request up to 5 mm of extra vertical target motion per control, preserving the sampled jaw and bounding horizontal command change to 0.5 mm"+source[b:]
compile(source,'queue_vertical_carry','exec')
(here/'queue_vertical_carry.py').write_text(source,'utf8')
