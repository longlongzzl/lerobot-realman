"""Compare the three matched PPO runs and count real upper-stage samples during learning."""
import json
from pathlib import Path

base = Path('/data4/py')
native = base / 'codex_tower_supported_upper_trace_s1_2222_20261125_r1/artifacts/native'
old = base / 'codex_tower_phase_handoff_s1_2222_20261123_r3/artifacts/native'
long = base / 'codex_tower_upper_credit_s1_2222_20261124_r1_recover410/artifacts/native'
gate = native / 'STAGE_DISCOUNT.jsonl'
history = {}
last = {'upper_step_count': 0, 'observed_lane_steps': 0}
if gate.is_file():
    for line in gate.read_bytes().splitlines():
        x = json.loads(line)
        assert x['lower_gamma'] == x['lower_lambda'] == .95 and x['upper_gamma'] == .99 and x['upper_lambda'] == 1.
        hi = x['upper_step_count'] - last['upper_step_count']
        all_steps = x['observed_lane_steps'] - last['observed_lane_steps']
        assert all_steps > 0 and 0 <= hi <= all_steps
        history[x['iteration']] = dict(upper=hi, total=all_steps, cumulative_upper=x['upper_step_count'])
        last = x


def outcomes(path):
    if not path.is_file():
        return None
    e = json.loads(path.read_bytes())
    assert e['episodes'] == 256
    q = e['physical_quality_counts']
    p = e['placement_counts']
    pairs=[s['physical_quality'] for s in e['scenes']]
    def cooccur(key):
        return sum(ab[0] and event[1] for scene in pairs for ab,event
                   in zip(scene['placement10_flags'],scene[key]))
    return dict(model=e['model_digest'], red_grip=q['grasp3_counts'][0],
                red_lift=q['stable_lift4cm10_counts'][0], lower=p['ab_released_stable10'],
                red_lift_and_lower=sum(placed[0] and lifted[0] for scene in pairs for placed,lifted in
                                       zip(scene['placement10_flags'],scene['stable_lift4cm10_flags'])),
                lower10_at_end=sum(placed[0] and end[0] for scene in pairs for placed,end in
                                   zip(scene['placement10_flags'],scene['placement_end_flags'])),
                held_over_1cm_within20mm=sum(scene['clean_carry_xy']['ever_within_20mm'] for scene in pairs),
                ab_pose_ready=p['ab_pose_ready_ever'],
                lower_end=p['ab_released_stable_end'], green_grip=q['grasp3_counts'][1],
                green_lift=q['stable_lift4cm10_counts'][1], lower_and_green_grip=cooccur('grasp3_flags'),
                lower_and_green_lift=cooccur('stable_lift4cm10_flags'), upper=p['ca_pose_ready_ever'],
                upper10=p['both_released_good10'], tower=e['success'])


rows = []
for path in sorted(native.glob('evaluation_*.json')):
    it = int(path.stem.split('_')[-1])
    current = outcomes(path)
    stock = outcomes(old/path.name)
    rows.append(dict(it=it, step=it*12288, samples=history[it], candidate=current, stock=stock,
                     matches_stock_weights=current['model']==stock['model'], long=outcomes(long/path.name)))
print(json.dumps(dict(rows=rows, latest_gate=last)))
