"""Summarize measured contact, paired handoff controls and natural approach geometry."""
import json
import hashlib
from pathlib import Path
import sys

import numpy as np


def retention(rows):
    held = np.asarray([row['held'] for row in rows], dtype=bool)
    clean = np.logical_and.accumulate([row['clean'] for row in rows], axis=1)
    initial = np.array([bool(row['initial'][5]) for row in rows])
    continuous = held & clean
    first_loss = np.where(held.all(1), held.shape[1] + 1, (~held).argmax(1) + 1)
    lost = initial & (first_loss <= held.shape[1])
    return dict(
        starts=len(rows), held_at_reset=int(initial.sum()),
        held_first_action=int((initial & held[:, 0]).sum()),
        held_and_clean_first_20=int((initial & continuous[:, :20].all(1)).sum()),
        held_and_clean_first_32=int((initial & continuous.all(1)).sum()),
        lost_during_32=int(lost.sum()),
        median_first_loss_if_lost=float(np.median(first_loss[lost])) if lost.any() else None,
        median_first_jaw_target_rad=float(np.median([row['jaw_target'] for row in rows])),
        median_first_gap_mm=float(np.median([row['gap_after_mm'][0] for row in rows])),
        max_reset_mismatch=float(max(row['matched_error'] for row in rows)),
    )


def review(root):
    with np.load(root / 'natural_capture.npz') as data:
        trace = data['trace']
    assert trace.shape == (320, 32, 8) and np.isfinite(trace).all()
    distance = np.linalg.norm(trace[:, :, :3], axis=2)
    nearest = trace[distance.argmin(0), np.arange(distance.shape[1])]
    natural = dict(
        starts=distance.shape[1], ever_grasped=int(trace[:, :, 5].any(0).sum()),
        ever_ready=int((trace[:, :, 4] >= .5).any(0).sum()),
        within_30mm=int((distance.min(0) <= .03).sum()),
        median_closest_mm=float(1000*np.median(distance.min(0))),
        median_gap_at_closest_mm=float(1000*np.median(nearest[:, 3])),
        median_local_xyz_at_closest_mm=(1000*np.median(nearest[:, :3], axis=0)).tolist(),
        largest_offset_axis_counts=np.bincount(abs(nearest[:, :3]).argmax(1), minlength=3).tolist(),
    )
    rows = json.loads((root / 'grasp_probe.json').read_text(encoding='utf-8'))
    by_mode = {mode: sorted((r for r in rows if r['kind']==1 and r['mode']==mode),
                            key=lambda r:r['pick'])
               for mode in ('policy', 'retain_jaw', 'retain_arm', 'retain_both')}
    ids = [r['pick'] for r in by_mode['policy']]
    assert ids and len(ids)==len(set(ids))
    assert all([r['pick'] for r in block]==ids for block in by_mode.values())
    near = np.array([r['initial'] for r in rows if r['kind']==3 and r['mode']=='initial'])
    result = dict(natural=natural, handoff={k:retention(v) for k,v in by_mode.items()})
    if len(near):
        ready = near[:, 4] >= .5
        result['near_starts'] = dict(starts=len(near), held=int(near[:, 5].sum()),
            ready_unheld=int((ready & (near[:, 5]==0)).sum()),
            clean_ready_unheld=int((ready & (near[:, 5]==0) & (near[:, 6]==0)).sum()),
            median_gap_mm=float(1000*np.median(near[:, 3])))
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    output = json.dumps(review(root), indent=2)
    print(output)
    (root / 'grasp_summary.json').write_text(output, encoding='utf-8')
    probe = (root/'grasp_probe.json').read_bytes()
    rows = json.loads(probe)
    held = [r['pick'] for r in rows if r['mode']=='retain_both' and r['initial'][5]
            and not r['initial'][6] and all(r['held'][:20]) and all(r['clean'][:20])]
    ready = [r['pick'] for r in rows if r['mode']=='initial' and r['kind']==3 and
             r['initial'][4]>=.5 and not r['initial'][5] and not r['initial'][6]]
    assert held and ready and not set(held).intersection(ready)
    manifest = dict(probe_sha256=hashlib.sha256(probe).hexdigest(), held=held, ready_unheld=ready)
    (root/'grasp_practice.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
