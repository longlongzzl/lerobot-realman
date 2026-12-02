"""Measure first-minibatch KL at paper candidate learning rates before the real Adam step."""
import json
import math
from pathlib import Path
import sys

import torch
from torch.distributions import Normal, kl_divergence
from torch.optim.optimizer import register_optimizer_step_pre_hook


RATES = (3e-4, 1e-4, 3e-5, 1e-5, 3e-6)


def bind(paper):
    original = paper.Agent.get_action_and_value
    minbatch = {}

    def observe(agent, *args, **kwargs):
        result = original(agent, *args, **kwargs)
        caller = sys._getframe(1)
        local = caller.f_locals
        if (not minbatch and caller.f_code is paper.train.__code__ and 'mb_inds' in local
                and 'b_logprobs' in local and not Path('START_CHECK.json').exists()):
            old = local['b_logprobs'][local['mb_inds']]
            model = result[1]
            approx = (torch.expm1(model.detach() - old) - (model.detach() - old)).mean().item()
            minbatch.update(agent=agent, obs=args[0], zero_update_kl=approx)
        return result

    def before_step(optimizer, _args, _kwargs):
        if not isinstance(optimizer, torch.optim.Adam) or not minbatch:
            return
        agent, obs = minbatch['agent'], minbatch['obs']
        all_params = [(name, p) for name, p in agent.named_parameters() if p.grad is not None]
        snapshots = {name: p.detach().clone() for name, p in all_params}
        later = ('actor_mean.', 'actor_logstd', 'private_state_fc.')
        earlier = ('feature_net.', 'img_proj.')
        groups = {'actor_head': [(n, p) for n, p in all_params if n.startswith(later)],
                  'visual_and_state_backbone': [(n, p) for n, p in all_params if n.startswith(earlier)],
                  'all_parameters': all_params}
        assert not optimizer.state and len(optimizer.param_groups) == 1
        params = optimizer.param_groups[0]
        assert params['eps'] == 1e-5 and params['weight_decay'] == 0
        results = {}

        def actor_distribution():
            mean = agent.get_action(obs, None, deterministic=True)
            return Normal(mean, agent.actor_logstd.detach().clone().exp().expand_as(mean))

        with torch.no_grad():
            original_dist = actor_distribution()
            for name, group in groups.items():
                results[name] = {}
                try:
                    for rate in RATES:
                        for key, p in group:
                            # Exact direction of the first bias-corrected Adam step, before adding LR.
                            delta = p.grad / (p.grad.abs() + params['eps'])
                            p.copy_(snapshots[key] - rate * delta)
                        current = kl_divergence(original_dist, actor_distribution()).sum(-1).mean().item()
                        assert math.isfinite(current)
                        results[name][str(rate)] = current
                finally:
                    for key, p in group:
                        p.copy_(snapshots[key])
            assert all(torch.equal(p, snapshots[key]) for key, p in all_params)
        eligible = [rate for rate in RATES if results['all_parameters'][str(rate)] <= 0.01]
        start = dict(zero_update_kl=minbatch['zero_update_kl'], minibatch_kl_scan=results,
                     selected_learning_rate=max(eligible) if eligible else None, exact_weights_restored=True)
        temp = Path('START_CHECK.tmp')
        temp.write_text(json.dumps(start, indent=2, allow_nan=False) + '\n')
        temp.replace('START_CHECK.json')
        if abs(start['zero_update_kl']) >= 1e-4 or not eligible:
            raise RuntimeError('Native zero-update KL or first-update learning-rate check failed')
        params['lr'] = max(eligible)
        print('NATIVE_FIRST_BATCH_KL', json.dumps(start), flush=True)
        minbatch.clear()

    paper.Agent.get_action_and_value = observe
    return register_optimizer_step_pre_hook(before_step)
