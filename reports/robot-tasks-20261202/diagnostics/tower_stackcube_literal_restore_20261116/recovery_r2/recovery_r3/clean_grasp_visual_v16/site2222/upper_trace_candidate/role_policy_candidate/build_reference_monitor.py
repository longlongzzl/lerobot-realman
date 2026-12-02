"""Build read-only reports and a checkpoint saver for the cold reference learner."""
from pathlib import Path

here = Path(__file__).resolve().parent
reference = 'released_stack_roles_ref095_s1_2222_20261126_r1'
original = 'supported_upper_trace_s1_2222_20261125_r1'

def sibling(name):
    return (here.parent / name).read_text('utf8').replace(original, reference)

def save(name, code):
    compile(code, name, 'exec')
    (here / name).write_text(code, 'utf8')

watch = sibling('watch_supported_discount.py').replace('STAGE_DISCOUNT.jsonl', 'RELEASE_EXPOSURE.jsonl')
watch = watch.replace('print(json.dumps(dict(', '''overlaps = {}
if e:
    for key in ('grasp3_flags', 'stable_lift4cm10_flags', 'placement_end_flags'):
        block = 0 if key == 'placement_end_flags' else 1
        overlaps[key] = sum(a[0] and b[block] for s in e['scenes'] for a, b in
                            zip(s['physical_quality']['placement10_flags'], s['physical_quality'][key]))
print(json.dumps(dict(same_episode=overlaps,''')
save('watch_reference_training.py', watch)
preserve = sibling('preserve_placement_weights.py').replace('supported_upper_trace_checkpoints_2222_20261125','released_roles_ref095_checkpoints_2222_20261126')
save('preserve_reference_weights.py', preserve)
verify = sibling('verify_finished_training.py').replace('STAGE_DISCOUNT.jsonl', 'RELEASE_EXPOSURE.jsonl')
verify = verify.replace("gate['observed_lane_steps']==29995008 and gate['upper_lambda']==1.0 and gate['lower_gamma']==.95",
                        "gate['observed_post_control_steps']==29995008 and gate['gamma']==gate['gae_lambda']==.95")
save('verify_reference_finished.py', verify)
transport = (here/'score_held_green_transport.py').read_text('utf8').replace(
    "names=['diag_tower_release_role_policy_1640_2222_20261126','diag_tower_release_role_unseen_1640_2222_20261126']",
    "names=['diag_tower_reference_release_roles_1640_2222_20261126']")
save('score_reference_transport.py', transport)
