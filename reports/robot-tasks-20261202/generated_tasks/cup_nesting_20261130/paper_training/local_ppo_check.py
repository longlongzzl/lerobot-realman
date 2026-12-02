"""CPU verification of the frozen paper network using an isolated interface fixture."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import gymnasium as gym
import torch


def check(source):
    raw = source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == '45368e05a7da0b9658019c677d26be1b48a6aff879a728f0d0e6082a399ec939'
    tree = ast.parse(raw)
    # The Windows runtime lacks the project's vector wrappers. Exclude only
    # those import statements in this CPU fixture; every definition is intact.
    tree.body = [node for node in tree.body if not (
        (isinstance(node, ast.ImportFrom) and node.module.startswith('mani_skill')) or
        (isinstance(node, ast.Import) and any(alias.name.startswith('mani_skill') for alias in node.names)))]
    module = ModuleType('frozen_paper_cpu_fixture')
    sys.modules[module.__name__] = module
    exec(compile(tree, str(source), 'exec'), module.__dict__)
    torch.set_num_threads(2)
    torch.manual_seed(113001)
    rois = ('gripper', 'small_cup', 'large_cup')
    mock_env = SimpleNamespace(unwrapped=SimpleNamespace(single_action_space=gym.spaces.Box(-1, 1, (8,))))
    rgb = torch.randint(0, 256, (8, 128, 128, 3), dtype=torch.uint8)
    state = torch.randn((8, 22))
    obs = {'rgb_0': rgb, 'state': state}
    private = torch.randn((8, 21))
    agent = module.Agent('softmax', .2, mock_env, obs, '4', 10, 5, torch.device('cpu'),
                         0, private.shape[-1], 1, 1, 1, roi_keys=rois)
    labels = dict(obs, **{f'roi_bbox_0_{name}': torch.tensor([[23, 37, 88, 105]]).repeat(8, 1) for name in rois})
    with torch.no_grad():
        action = agent.get_action(obs, private, deterministic=True)
        comparison = agent.get_action(labels, private * -11, deterministic=True)
        assert torch.equal(action, comparison)
        action_sample, logp, entropy, values, apc, _ = agent.get_action_and_value(
            labels, action, None, torch.zeros(8), private, None, adv=torch.linspace(-2, 2, 8))
    assert action.shape == (8, 8)
    assert all(torch.isfinite(x).all() for x in (action_sample, logp, entropy, values, apc))
    assert agent.last_pred_bboxes.shape == (8, 3, 4)
    assert agent.last_attn_logits['rgb_0'].ndim == 4
    return {'frozen_ppo_sha256': sha, 'actor_output_shape': list(action.shape),
            'critic_values_shape': list(values.shape), 'roi_prediction_shape': list(agent.last_pred_bboxes.shape),
            'rgb_actor_ignores_privileged_and_gt_roi': True,
            'cfa_and_advantage_aware_privileged_contrastive_forward': True,
            'fixture_only': True, 'actual_optimizer_updates': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = check(args.source)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
