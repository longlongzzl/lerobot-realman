"""Aggregate independent held-out rollouts and check reset matching and model hashes."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def median(values):
    return float(np.median(values)) if len(values) else None


def summarize(root):
    receipt = json.loads((root/'RESULT.json').read_bytes())
    if receipt['checkpoint_sha']:
        assert hashlib.sha256((root/'home_finetuned.pt').read_bytes()).hexdigest()==receipt['checkpoint_sha']
    out={}
    for mode in sorted({row['mode'] for row in receipt['cases']}):
        n=entered=held=success=ever=native=near=0
        entered_error=[]
        closest_held=[]
        end_error=[]
        held_under_threshold=[]
        triggered_lost=[]
        command_vs_state=[]
        end_target_error=[]
        reset_max=0.
        for seed in receipt['test_seeds']:
            row=json.loads((root/f'{mode}_{seed}.json').read_bytes())
            parent=json.loads((root/f'parent_{seed}.json').read_bytes())
            for key in ('initial_cube','q_home'):
                reset_max=max(reset_max,float(np.max(np.abs(np.array(row[key])-np.array(parent[key])))))
            ids=np.array(row['entry_step'])>0
            hold=np.array(row['held_flags'])
            err=np.array(row['end_error'])
            entered_error.extend(np.array(row['entry_err'])[ids]); closest_held.extend(np.array(row['best_error_held'])[ids])
            end_error.extend(err[ids]); held_under_threshold.extend(err[ids & hold]); triggered_lost.extend(err[ids & ~hold])
            n+=row['n']; entered+=row['trigger']; held+=row['held_end'];success+=row['strict_physical_end'];ever+=row['strict_physical_ever'];native+=row['native_end']
            near+=int(((err<.20)&ids).sum())
            path=root/f'{mode}_{seed}.npz'
            if path.exists():
                with np.load(path) as f:
                    data=f['values']; qhome=f['q_home']
                    target=data[-1,:,7:14]; actual=data[-1,:,:7]
                    assert np.allclose(err,np.linalg.norm(actual-qhome,axis=1),atol=1e-4)
                    assert np.allclose(actual-qhome,np.array(actual)-np.array(row['q_home']),atol=1e-5)
                    end_target_error.extend(np.linalg.norm(target-qhome,axis=1)[ids])
                    command_vs_state.extend(np.linalg.norm(target-actual,axis=1)[ids])
        out[mode]=dict(n=n,qualified_pick=entered,physical_held_end=held,physical_home_end=success,
                       physical_home_ever=ever,native_home_end=native,
                       end_near_target_after_pick=near,max_reset_difference=reset_max,
                       median_entry_error=median(entered_error),median_best_error_while_held=median(closest_held),
                       median_end_error_after_pick=median(end_error),
                       median_end_error_still_held=median(held_under_threshold),
                       median_end_error_lost=median(triggered_lost),
                       median_end_drive_to_home=median(end_target_error),median_end_drive_to_actual=median(command_vs_state))
    return dict(checkpoint_sha=receipt['checkpoint_sha'],fit_samples=receipt['samples'],
                train_seeds=receipt['train_seeds'],test_seeds=receipt['test_seeds'],conditions=out)


if __name__=='__main__':
    result={label:summarize(path) for label,path in [('measured_position_feedback',ROOT),('drive_target_ramp',ROOT/'target_ramp')]}
    path=ROOT/'STUDY_SUMMARY.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for label,r in result.items():
        for m,d in r['conditions'].items():
            print(label,m,d['qualified_pick'],d['physical_held_end'],d['physical_home_end'],d['native_home_end'],
                  d['end_near_target_after_pick'],d['median_end_drive_to_home'],d['median_end_drive_to_actual'])

