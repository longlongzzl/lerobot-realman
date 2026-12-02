"""Summarize the matched final evaluations using identical first episodes in each arm."""
import json
from pathlib import Path

NAMES = {'stage':'broom_rear_stage_510_20261129_r1','control':'broom_rear_control_510_20261129_r1'}

def load(path):
    return json.loads(path.read_text())

def compare(group, names=NAMES):
    paired = {}
    metrics = {}
    scenes = {}
    for arm, name in names.items():
        r = group/name
        completed = load(r/'COMPLETED.json')
        assert completed['new_policy_controls']==10002432
        report = load(r/'evaluations/iteration_1974/EVAL_RESULT.json')
        recovery = load(r/'MISS_RECOVERY_RESULT.json')
        assert report['episodes']==recovery['episodes']==64
        rows = {}
        scenes[arm] = {}
        for b in report['results']:
            scenes[arm][b['seed']] = {k:b['initial'][k] for k in ('paper','pan','diameter_m','robot','camera_fov','light_last')}
            for e in b['episodes']:
                rows[b['seed'],e['env']] = e
        assert len(rows)==64
        staged = sum(bool(e['rear_stage']) for e in rows.values())
        pushed = sum(bool(e['effective_push_after_stage']) for e in rows.values())
        assert pushed<=staged
        paired[arm] = rows
        miss=recovery['first_miss']
        metrics[arm] = dict(episodes=64,clean_stage=report['clean_rear_staged'],
                            clean_stage_rate=report['clean_rear_staged']/64,staged=staged,
                            pushed_at_least_2mm_after_stage=pushed,
                            conditional_push_rate=(pushed/staged if staged else None),
                            success=report['success'],success_rate=report['success']/64,
                            success_within_height=report['sweeps_within_height'],
                            first_miss=miss,distinct_resweep=recovery['distinct_resweep'],
                            resweep_success=recovery['successful_distinct_resweep'],
                            resweep_success_given_miss=(recovery['successful_distinct_resweep']/miss if miss else None))
    assert scenes['stage']==scenes['control'] and paired['stage'].keys()==paired['control'].keys()
    wins = {arm:sum(bool(e['success']) and not paired[other][key]['success'] for key,e in paired[arm].items())
            for arm,other in [('stage','control'),('control','stage')]}
    return dict(checkpoint=1974,matched_scenes=64,metrics=metrics,unique_successes=wins)

if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))
