"""Predeclare four additional scenes for an independent frozen comparison of the deployable handoff."""
from pathlib import Path

here=Path(__file__).resolve().parent
original='diag_tower_release_role_policy_1640_2222_20261126'
job='diag_tower_release_role_unseen_1640_2222_20261126'
source=(here/'queue_release_physical_check.py').read_text('utf8')
checked=(here/'score_release_physical_check.py').read_text('utf8')
seeds=[215831,675793,784331,359263]
old='[839117,593471,713923,427661]'
def once(text,a,b):
    assert text.count(a)==1,a[:160]
    return text.replace(a,b)
source=once(source,"JOB="+repr(original),"JOB="+repr(job))
source=once(source,'seeds='+old,'seeds='+repr(seeds))
source=once(source,'seed=839117,deterministic=True','seed=215831,deterministic=True')
source=source.replace('stored beside each observation.','stored beside each observation on four newly declared seeds.')
checked=checked.replace(original,job)
checked=once(checked,"seeds="+old,"seeds="+repr(seeds))
checked=once(checked,'    reference=oldraw[seed]','    assert seed not in oldraw')
checked=once(checked,"s0['initial']==s1['initial']==reference['initial']","s0['initial']==s1['initial']")
checked=once(checked,"assert all(np.allclose(s['initial_pose'],reference['initial_pose'],atol=1e-5,rtol=0) for s in (s0,s1))","assert np.allclose(s0['initial_pose'],s1['initial_pose'],atol=1e-5,rtol=0)")
checked=once(checked,"    assert s0['rows']==reference['rows']","    assert s0['episodes']==s1['episodes']==32")
checked=checked.replace('repeated_native=repeat','paired_baseline_episodes=repeat')
for name,body in [('queue_release_new_scenes',source),('score_release_new_scenes',checked)]:
    compile(body,name,'exec')
    (here/(name+'.py')).write_text(body,'utf8')
