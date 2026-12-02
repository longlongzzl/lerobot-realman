from pathlib import Path

here=Path(__file__).resolve().parent
site=here.parents[1]
header=(site/'independent_credit_formal_entry.py').read_text('utf8').split('def rank(scene,lane):')[0]
prior=(here/'held_target_response_body.py').read_text('utf8')
helpers=prior[prior.index('def rng_state():'):prior.index('def rollout(')]
main=prior[prior.index('env=make_env()'):]
a=main.index('        same=rng_state()')
b=main.index('    assert tensor_digest',a)
main=main[:a]+"""        report['scenes'].append(rollout(env,net,seed))
        tmp=art/'REPORT.pending'
        tmp.write_text(json.dumps(report,allow_nan=False))
        tmp.replace(art/'REPORT.json')
"""+main[b:]
main=main.replace("for s in report['scenes'])==256","for s in report['scenes'])==1024")
native=header+helpers+(here/'sample_upper_coverage_body.py').read_text('utf8')+'\n'+main
compile(native,'sample_upper_coverage','exec')
source=(here/'queue_held_target_response.py').read_text('utf8').replace('diag_tower_held_goal_response_1640_2222_20261126','diag_tower_sample_upper_1640_2222_20261126')
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
source=source.replace("recipe.update(seeds=[30001,30002,30003,30004],target_translation_m=.03,conditions=[-1,1])",
    "recipe.update(seeds=list(range(411031,411063)),action_seed_offset=901217,alpha=1.,policy_sampler='native_get_action_and_value')")
source=source.replace("evaluation_episodes=256","evaluation_episodes=1024")
a=source.index("method='")
b=source.index("training_job=False",a)
source=source[:a]+"method='Frozen native PPO Gaussian sampling from HOME on 1024 new episodes. Measure how often natural carries reach the actual upper release region and which jaw actions are sampled there.',seed=411031,deterministic=False,"+source[b:]
compile(source,'queue_sample_upper_coverage','exec')
(here/'queue_sample_upper_coverage.py').write_text(source,'utf8')
