"""Check paired starting states, trained weights and recorded end points across the experiments."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


root = Path(__file__).resolve().parent
before = root/'drawer_v44_soft_probe_20261126_r3'
trained = root/'drawer_v44_soft_train_20261126_r2'
tail = root/'drawer_v44_soft_eval_round256_20261126_r1'
modes = ('absolute', 'current_delta')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_members(path):
    with ZipFile(path) as archive:
        return {name.split('/',1)[1]:hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}


def main():
    for folder in (before, trained, tail):
        assert (folder/'COMPLETED.json').is_file()
    legacy = root.parents[1]/'diagnostics/ckpt_901_success0.812_v44_drawer.pt'
    expected = '1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
    assert sha(legacy) == expected == read(trained/'RUN_CONTRACT.json')['weight']
    h = [json.loads(line) for line in (trained/'health.jsonl').read_text().splitlines() if line]
    assert [v['round'] for v in h] == list(range(1, 257))
    assert all(v['training_controls_each'] == v['round']*12288 and v['healthy'] for v in h)
    results = {'cabinet_mass_kg': 5, 'friction_coefficient': .5, 'original_sha256': expected,
               'natural_seeds': [761101, 761102], 'controls_each': h[-1]['training_controls_each'],
               'modes': {}}
    for i, mode in enumerate(modes):
        final_actor = trained/(mode+'_actor_r256.pt')
        actor_hash = sha(final_actor)
        assert actor_hash == sha(tail/(mode+'_actor_r256.pt'))
        assert checkpoint_members(final_actor) == checkpoint_members(trained/(mode+'_actor.pt'))
        natural = read(trained/'checked.json')['free_after_ft_'+mode]
        base = read(before/'checked.json')['free_before_base_'+mode]
        for seed in results['natural_seeds']:
            with np.load(trained/f'free_after_ft_{mode}_{seed}.npz') as trained_run, np.load(before/f'free_before_base_{mode}_{seed}.npz') as original:
                for field in ('home', 'root'):
                    np.testing.assert_allclose(trained_run[field], original[field], rtol=0, atol=1e-6)
        diagnostic = read(tail/'checked.json')['heldout_postrelease'][mode]
        with np.load(tail/('tail_'+mode+'.npz')) as z:
            valid = z['valid']
            history = z['history'][:, valid]
            cols = z['columns'].tolist()
            home = z['home'][None, valid]
            joints = z['joints'][:, valid]
            targets = z['targets'][:, valid]
            error = np.abs(joints-home).max(2)
            np.testing.assert_allclose(error, history[:, :, cols.index('home_error')], atol=1e-6)
            gap = history[:, :, cols.index('gap')]
            diagnostic.update(
                distinct_source_home_poses=int(len(np.unique(z['home'][valid], axis=0))),
                median_start_max_joint_error_rad=float(np.median(z['start'][valid,-1])),
                median_end_max_joint_error_rad=float(np.median(error[-1])),
                median_peak_target_tracking_error_rad=float(np.median(np.abs(targets-joints).max(axis=(0,2)))),
                median_end_max_target_home_error_rad=float(np.median(np.abs(targets[-1]-home[0]).max(axis=1))),
                share_arm_actions_at_or_beyond_clip=float((np.abs(z['actions'][:,valid,:7])>=1).mean()),
                joint_home_at_any_frame=int((error.min(axis=0)<=.15).sum()),
                median_best_max_joint_error_rad=float(np.median(error.min(axis=0))),
                reclosed_to_25mm=int((gap.min(axis=0)<=.025).sum()),
                median_end_gap_mm=float(np.median(gap[-1])*1000),
                postrelease_handle_recontact=int((history[:,:,cols.index('force')].max(axis=0)>=.5).sum()),
                postrelease_rail_drift_over_10mm=int((history[:,:,cols.index('rail_slide')].max(axis=0)>.01).sum()),
                positive_gripper_command_fraction=float((z['actions'][:,valid,-1]>0).mean()),
            )
        counts = [row['ppo'][i]['updates'] for row in h]
        fields = ('n', 'grasp', 'opened', 'released', 'final', 'moved', 'moved_before_grasp', 'clean_at_release',
                  'joint_home_at_end', 'live_grip_target_max_error_rad')
        results['modes'][mode] = {
            'actor_sha256': actor_hash, 'ppo_minibatch_updates': sum(counts), 'ppo_max_possible': 64*len(h),
            'ppo_rounds_with_zero_updates': counts.count(0),
            'natural_before': {k:base[k] for k in fields}, 'natural_after': {k:natural[k] for k in fields},
            'postrelease_only': diagnostic,
        }
    results['reward_audit'] = read(tail/'checked.json')['reward_audit']
    results['development'] = {f.stem:read(f) for f in sorted(trained.glob('development_*.json'))}
    path = root/'verified_comparison.json'
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
