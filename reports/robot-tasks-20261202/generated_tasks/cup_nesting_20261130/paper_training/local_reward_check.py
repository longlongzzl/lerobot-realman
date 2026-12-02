"""Check the exact new reward code against semantic cup-nesting states."""
import ast
import json
from pathlib import Path

import torch


root = Path(__file__).resolve().parent
tree = ast.parse((root / 'paper_cup_env.py').read_bytes())
controller = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CupNestingEnv')
definition = next(node for node in controller.body if isinstance(node, ast.FunctionDef) and node.name == 'compute_dense_reward')
namespace = {'torch': torch}
exec(compile(ast.Module(body=[definition], type_ignores=[]), str(root / 'paper_cup_env.py'), 'exec'), namespace)
reward = namespace['compute_dense_reward']


cases = {
    'reach': (.005, False, .0, .10, .0332, False, False, False, False),
    'grasp': (.005, True, .0, .10, .0332, False, False, False, False),
    'lift': (.005, True, .06, .10, -.0268, False, False, False, False),
    'carry': (.005, True, .06, .01, -.0268, False, False, False, False),
    'insert': (.005, True, .007, .01, .0262, False, False, False, False),
    'released_seat': (.14, False, .0032, .01, .030, False, True, False, False),
    'stable_seat': (.14, False, .0032, .01, .030, True, True, False, False),
    'drop_outside': (.14, False, .0, .10, .0332, False, False, False, False),
    'gripper_hits_receiver': (.005, False, .007, .01, .0262, False, False, False, True),
}
names = ('reach_m', 'pair', 'height_m', 'xy_error_m', 'depth_m', 'success', 'seated', 'table_contact', 'receiver_contact')
inputs = {key: torch.tensor(values) for key, values in zip(names, zip(*cases.values()))}
inputs.update(rim_z_m=torch.full((len(cases),), .0332), floor_z_m=torch.full((len(cases),), .0032),
              upright=torch.ones(len(cases)))
values = dict(zip(cases, reward(None, None, None, inputs).tolist()))
assert values['reach'] < values['grasp'] < values['lift'] < values['carry'] < values['insert']
assert values['insert'] < values['released_seat'] < values['stable_seat']
assert values['drop_outside'] < values['reach'] and values['gripper_hits_receiver'] < 0


def discounted(sequence):
    return sum((.99 ** i) * values[phase] / 14 for i, phase in enumerate(sequence))


sequences = {'no_grasp': ['reach'] * 300, 'held_at_source': ['reach'] * 30 + ['grasp'] * 270,
             'lift_and_drop': ['reach'] * 30 + ['grasp'] * 20 + ['lift'] * 30 + ['drop_outside'] * 220,
             'complete': ['reach'] * 30 + ['grasp'] * 20 + ['lift'] * 30 + ['carry'] * 20 + ['insert'] * 25
                         + ['released_seat'] * 10 + ['stable_seat'] * 165}
returns = {name: discounted(path) for name, path in sequences.items()}
assert returns['complete'] > max(v for k, v in returns.items() if k != 'complete')
data = dict(semantic_states=True, native_rollouts=False, gamma=.99, values=values, discounted_returns=returns)
(root / 'LOCAL_REWARD_CHECK.json').write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data, indent=2))
