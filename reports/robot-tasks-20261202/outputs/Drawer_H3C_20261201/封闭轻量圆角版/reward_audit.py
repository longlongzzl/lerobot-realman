"""Replay the exact training score on recorded physics and check shortcut cases."""
import json
from pathlib import Path
from statistics import median
import torch
from rounded_reward import TaskScore


def replay(rows, hold_gap):
    def t(x):
        return torch.tensor([x])
    first=rows[0]
    score=TaskScore(t(float(first['reach_distance'])),t(float(first['ext'])),t(False),t(False),hold_gap)
    output=[]
    outside=False
    for r in rows:
        escaped=outside or r['shift']>.1
        reward,_=score.advance(t(float(r['reach_distance'])),t(float(r['ready'])),t(float(r['gap'])),
                               t(r['held']),t(float(r['ext'])),t(float(r['force'])),
                               t(r['clean']),t(r['forbidden']),t(float(r['shift'])),t(escaped),t(escaped and not outside))
        outside=escaped
        output.append((float(reward),bool(score.stable),bool(score.opened),bool(score.completed)))
    return output


def audit(probe,hold_gap):
    sample=dict(reach_distance=.004,ext=0.,ready=1.,gap=hold_gap,held=True,dist=.004,force=5.,
                clean=True,forbidden=False,shift=0.)
    hold=[dict(sample) for _ in range(22)]
    pull=[dict(sample,ext=.065*i/20) for i in range(1,21)]
    release=dict(sample,ext=.065,dist=.075,reach_distance=.075,gap=.070,held=False,force=0.)
    good=replay(hold+pull+[release]*5,hold_gap)
    assert good[18][1:]==(False,False,False) and good[19][1]
    assert good[-2][1:]==(True,True,False) and good[-1][3]
    for label,rows in [('pushed', [dict(sample,held=False,ext=.065)]*20+[release]*8),
                       ('preopened', [dict(sample,ext=.065)]*24+[release]*8),
                       ('collision', hold+[dict(r,clean=False,forbidden=True) for r in pull+[release]*8]),
                       ('still_touching',hold+pull+[dict(release,force=1.)]*8),
                       ('straddling_outer_post',hold+pull+[dict(release,dist=.061,reach_distance=.021)]*8),
                       ('rebound',hold+pull+[dict(release,ext=.045)]*8)]:
        assert not any(e[3] for e in replay(rows,hold_gap)),label
    far=dict(sample,held=False,reach_distance=.09,ready=0.,gap=.048)
    approach=replay([far]*2,hold_gap)[-1][0]
    closed=replay([dict(far,gap=.012)]*2,hold_gap)[-1][0]
    if not closed<approach<good[8][0]<good[-2][0]:raise AssertionError((closed,approach,good[8],good[-2]))
    records=[]
    for result in json.loads((probe/'geometry_results.json').read_text()):
        seed=result['seed']
        rows=json.loads((probe/f'trace_{seed}.json').read_text())
        scores=replay(rows,hold_gap)
        phases={phase:round(median(s[0] for r,s in zip(rows,scores) if r['phase']==phase),4)
                for phase in sorted(set(r['phase'] for r in rows))}
        at=[next((i+1 for i,s in enumerate(scores) if s[k]),None) for k in (1,2,3)]
        records.append(dict(seed=seed,stable=scores[-1][1],opened=scores[-1][2],first_hold_pull_clear=at,
                            withdrawn=scores[-1][3],median_reward_per_control=phases))
    assert any(r['withdrawn'] and r['first_hold_pull_clear'][2]<=480 for r in records),records
    return dict(hold_gap_m=hold_gap,early_close=closed,open_approach=approach,hold=good[8][0],
                clear=good[-2][0],shortcut_cases_passed=6,traces=records)


if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parent
    data=audit(Path(sys.argv[1]),json.loads((root/'grasp_practice.json').read_text())['measured_hold_gap_m'])
    (root/'REWARD_AUDIT.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data))
