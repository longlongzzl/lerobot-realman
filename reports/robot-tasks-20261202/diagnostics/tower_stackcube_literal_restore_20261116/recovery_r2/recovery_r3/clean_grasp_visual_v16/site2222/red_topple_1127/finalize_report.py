"""Join the verified, same-step frozen policy evaluations with their paired comparisons."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median

here=Path(__file__).resolve().parent
out=Path('D:/codex_project/机器人/outputs/Tower_三木块_红块碰倒惩罚_20261127')
def read(name):
    receipt=json.loads((here/(name+'.result.json')).read_bytes())
    assert receipt['rc']==0
    return receipt['data']
path=out/'叠放评估.json'
report=json.loads(path.read_bytes())
trained=read('verify_carry_finished')
assert report['controls']==29995008 and report['adam_updates']==382758
report['baseline_heldout']=read('score_baseline_heldout')
report['paired_after_ordered_lower']=read('paired_outcome')
report['reward']=dict(raw_toppled_penalty=2,normalized_toppled_penalty=.25,tilt_threshold_degrees=30,armed_after_released_lower_controls=10)
for group in ('fixed','heldout'):
    current,old=report[group],report['baseline_'+group]
    assert current['seeds']==old['seeds'] and current['model']==trained['learner']['model']
    check=read('check_eval_'+group)
    assert check['status']=='completed' and check['verified'] and check['receipt'] and check['teardown'] and len(check['scenes'])==8
    video=current['video']
    assert Path(video['file']).is_file() and hashlib.sha256(Path(video['file']).read_bytes()).hexdigest()==video['sha'] and video['frames']>0
    carry=read('carry_outcome_'+group)
    assert carry['episodes']==256 and carry['ordered_lifts']==current['counts']['ordered_green_lifts']
    assert carry['full']==current['counts']['full'] and carry['model']==current['model']
    current['after_ordered_green_lift']=dict(within_20mm_while_held_and_lower_supported=carry['summary']['ever_xy20'],
        reached_placement_tolerance=carry['summary']['ever_position_ok'],stable_upper_pose=carry['summary']['ever_top_pose'],
        first_hold_ended=carry['summary']['first_streak_exit'])
for group,x in report['paired_after_ordered_lower'].items():
    assert x['both_completed_lower']==sum(x[k] for k in ('old_only_topple','new_only_topple','both_topple','neither_toppled'))
report['training']=dict(seed=1,optimizer_states_at_start=0,best_full_on_256=trained['max_success'],
                       formal_evaluations=trained['formals'],exposure=trained['upper_exposure']['counts'])
tmp=path.with_suffix('.pending')
tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
os.replace(tmp,path)
print(json.dumps(dict(path=str(path),videos=[report[g]['video'] for g in ('fixed','heldout')]),ensure_ascii=False))
