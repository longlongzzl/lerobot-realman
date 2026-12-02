from pathlib import Path

here=Path(__file__).resolve().parent
base=here.parent/'upper_trace_candidate/role_policy_candidate/lifted_green_transport'
old='eval_tower_green_postlift_2441_fixed_2222_20261126'
fresh='eval_tower_red_topple_baseline_2441_heldout_2222_20261127'
def write(name,source):
    compile(source,name,'exec')
    (here/name).write_text(source,'utf8')
for subset in ('fixed','heldout'):
    code=(base/'score_carry_eval_2441_fixed.py').read_text('utf8').replace(old,'eval_tower_red_topple_2441_'+subset+'_2222_20261127')
    write('carry_outcome_'+subset+'.py',code)
source=(base/'queue_carry_contacts_2441.py').read_text('utf8').replace(old,fresh).replace("group='fixed'","group='heldout'")
before="if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:\n            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]"
assert source.count(before)==1
source=source.replace(before,"if (empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000\n                and dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]):")
write('queue_baseline_heldout.py',source)
check=(base/'check_carry_eval_2441_fixed.py').read_text('utf8').replace(old,fresh)
write('check_baseline_heldout.py',check)
audit=(here/'audit_baseline.py').read_text('utf8').replace(old,fresh)
before="assert total['episodes']==256 and total['ordered_lowers']==181 and total['toppled_ordered']==19"
after="""original=Path('/data4/py/eval_tower_green_postlift_2441_heldout_2222_20261126/artifacts')
prior=json.loads((original/'REPORT.json').read_bytes())
receipt=json.loads((folder/'EVALUATION_RECEIPT.json').read_bytes())
assert receipt['passed'] and receipt['training_steps']==receipt['optimizer_steps']==0
assert report['model']==prior['model'] and total['episodes']==256
for current, frozen in zip(report['scenes'], prior['scenes'],strict=True):
    for key in ('seed','original_episode_end_steps','first_rgb_sha256','first_actions','first_ticks','success_flags'):
        assert current[key]==frozen[key],key
    for key in ('placement10_flags','placement_end_flags','stable_lift4cm10_flags'):
        assert current['physical_quality'][key]==frozen['physical_quality'][key],key"""
assert audit.count(before)==1
# The remote evaluator's Python may predate strict zip. Both inputs have eight scenes.
after=after.replace("for current, frozen in zip(report['scenes'], prior['scenes'],strict=True):","assert len(report['scenes'])==len(prior['scenes'])==8\nfor current, frozen in zip(report['scenes'], prior['scenes']):")
write('score_baseline_heldout.py',audit.replace(before,after))

