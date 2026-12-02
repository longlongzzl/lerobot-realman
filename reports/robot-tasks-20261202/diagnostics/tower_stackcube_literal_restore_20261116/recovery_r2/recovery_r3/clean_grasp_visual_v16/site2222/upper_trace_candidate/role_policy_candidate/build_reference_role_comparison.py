"""Apply the verified change to the equal-step, original short-horizon Tower reference on identical new scenes."""
from pathlib import Path

here=Path(__file__).resolve().parent
old='diag_tower_release_role_unseen_1640_2222_20261126'
job='diag_tower_reference_release_roles_1640_2222_20261126'
source=(here/'queue_release_new_scenes.py').read_text('utf8')
score=(here/'score_release_new_scenes.py').read_text('utf8')
def once(s,a,b):
    assert s.count(a)==1,a[:120]
    return s.replace(a,b)
source=once(source,'JOB='+repr(old),'JOB='+repr(job))
source=once(source,"D=Path('/data4/py/codex_tower_supported_upper_trace_s1_2222_20261125_r1')","""stage=Path('/data4/py/codex_tower_supported_upper_trace_s1_2222_20261125_r1')
D=Path('/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3')
for filename in ['TRAIN_CONFIG.json','TRAIN_ENV.json','literal_two_placements.py','model_runtime.py','action_domain_training_bridge.py','full_task_factory.py']:
    assert (stage/filename).read_bytes()==(D/filename).read_bytes()
reference_args=json.loads((D/'TRAIN_CONFIG.json').read_bytes())['trainer_args']
assert reference_args['gamma']==reference_args['gae_lambda']==.95 and not (D/'stage_return_discount.py').is_file()""")
source=once(source,"method='From HOME,", "method='Use the equal-step original short-horizon reference. From HOME,")
score=score.replace(old,job)
score=once(score,"assert rep['model']==ref['model']==rep['donor_model']","assert rep['model']!=ref['model'] and rep['model']==rep['donor_model']")
for name,data in [('queue_reference_roles',source),('score_reference_roles',score)]:
    compile(data,name,'exec')
    (here/(name+'.py')).write_text(data,'utf8')
