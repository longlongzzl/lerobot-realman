"""Derive one from-scratch experiment from the finished post-lift recipe."""
import base64
import hashlib
import secrets
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent / 'upper_trace_candidate/role_policy_candidate/lifted_green_transport'
prior = 'green_postlift_stack_s1_2222_20261126_r1'
run = 'green_postlift_red_topple_s1_2222_20261127_r1'
prior_version = 'tower_green_postlift_stack_v1'
version = 'tower_green_postlift_red_topple_v1'
prior_work = '/data4/py/codex_tower_' + prior


def once(code, old, new):
    assert code.count(old) == 1, old
    return code.replace(old, new)


def write(name, code):
    compile(code, name, 'exec')
    (here / name).write_text(code, encoding='utf8')


def blob(code):
    return base64.b64encode(code.encode()).decode()


pair_original = (base / 'literal_two_placements.py').read_text('utf8')
marker = '  self.last_pair_rewards=dict(ab=ab.detach(),ca=ca.detach())'
pair = once(pair_original, marker, """  # CA's physical support is red. The recorded release survives a later loss of support.
  red_toppled = self.env._released_lower.ready & self.ca._compute_goal_cube_toppled()
  self.last_pair_rewards=dict(ab=ab.detach(),ca=ca.detach(),red_toppled=red_toppled.detach())""")
pair = once(pair, '  return ab+ca-table_cost(touch)', '  return ab+ca-table_cost(touch) - 2.0 * red_toppled.to(ab.dtype)')
write('literal_two_placements.py', pair)

training = (base / 'green_carry_training.py').read_text('utf8')
training = once(training, "'released_top_pose', 'stable_tower')", "'released_top_pose', 'stable_tower', 'after_lower_release', 'red_toppled')")
training = once(training, "after&loads&info['success']))", "after&loads&info['success'],\n                            u._released_lower.ready,pair.last_pair_rewards['red_toppled']))")
write('green_carry_training.py', training)

stage = (base / 'stage_green_training.py').read_text('utf8').replace(prior, run).replace(prior_version, version)
stage = once(stage, "nonce='2ce348d846154407a815f1737dc07dc2'", 'nonce='+repr(secrets.token_hex(16)))
stage = once(stage, "task_version='Tower-released-roles-green-postlift-stack-v1'", "task_version='Tower-released-roles-green-postlift-red-topple-v1'")
stage = once(stage, 'Keep the stock upper pose and release credit.', 'Subtract raw 2 per red-tilted control after the recorded lower release.')
add = [
    "prior_work=Path("+repr(prior_work)+")",
    "original_pairs=base64.b64decode(bundle['literal_two_placements.py'])",
    "assert original_pairs==(prior_work/'literal_two_placements.py').read_bytes()",
]
for name, body in [('literal_two_placements.py', pair), ('green_carry_training.py', training),
                   ('verify_red_topple.py', (here / 'verify_red_topple.py').read_text('utf8'))]:
    add.append('bundle[%r]=%r' % (name, blob(body)))

# Count falling and lower-layer coverage for every fixed evaluation, independently of PPO.
quality_changes = [
    ('        self.place_ever=torch.zeros(n,2,dtype=torch.bool,device=device)',
     '        self.place_ever=torch.zeros(n,2,dtype=torch.bool,device=device)\n        self.topple_seen=torch.zeros(n,dtype=torch.bool,device=device)'),
    ('        self.place_ever|=mask & (self.place_run>=10)',
     "        self.place_ever|=mask & (self.place_run>=10)\n        self.topple_seen |= active & self.place_ever[:,0] & u._stack_pairs.last_pair_rewards['red_toppled']"),
    ('placement_counts=dict(ab_pose_ready_ever=', 'placement_counts=dict(red_toppled_after_stable10=int(self.topple_seen.sum()),ab_pose_ready_ever='),
]
for old, new in quality_changes:
    add.append('change(%r,%r,%r)' % ('lift_quality.py', old, new))
add += [
    "BLOB=base64.b64encode(zlib.compress(json.dumps(bundle).encode())).decode()",
    "for obj in (SPEC, ROW): obj.update(red_topple_raw=2.0,red_topple_degrees=30,red_topple_gate='recorded_lower_release10')",
]
stage = once(stage, 'def sha(b):return', '\n'.join(add)+'\ndef sha(b):return')
stage = once(stage, "for name in ('literal_two_placements.py','green_carry_reward.py'):", 
    "assert original_pairs==(parity_work/'literal_two_placements.py').read_bytes()\nfor name in ('green_carry_reward.py',):")
stage = once(stage, "proofs['native_green_carry']=dict", "proofs['red_topple']=proof('verify_red_topple.py',{})\nproofs['native_green_carry']=dict")
stage = once(stage, "carry=green,contact=repair", "carry=green,red_topple=proofs['red_topple'],contact=repair")
write('stage.py', stage)
queue = (base / 'queue_green_training.py').read_text('utf8').replace(prior,run).replace(prior_version,version)
queue = once(queue, 'assert dispatcher.verified(row)', "assert proof['red_topple']['passed'] and proof['red_topple']['normalized_penalty']==.25\nassert row['red_topple_gate']=='recorded_lower_release10' and row['red_topple_raw']==2\nassert dispatcher.verified(row)")
write('queue.py', queue)

for name in ['watch_carry_training','preserve_carry_weights','follow_carry_training','verify_carry_finished']:
    code = (base / (name+'.py')).read_text('utf8').replace(prior,run).replace(prior_version,version)
    code = code.replace('diag_tower_green_postlift_checkpoints_2222_20261126', 'diag_tower_red_topple_checkpoints_2222_20261127')
    if name=='watch_carry_training':
        code = code.replace('codex_tower_released_stack_roles_ref095_s1_2222_20261126_r1', 'codex_tower_'+prior)
        code = code.replace("prev['reward_version']=='tower_phase_handoff_v1'", "prev['reward_version']=="+repr(prior_version))
        code = once(code, "out['latest']=dict(step=", "out['red_toppled_after_stable10']=result['placement_counts']['red_toppled_after_stable10']\n    out['latest']=dict(step=")
    if name=='follow_carry_training':
        code = code.replace('str(here.parents[2])','str(here.parent)')
    write(name+'.py',code)

