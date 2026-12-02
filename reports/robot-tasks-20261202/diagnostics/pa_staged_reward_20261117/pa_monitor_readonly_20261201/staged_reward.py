"""Two training stages, one unchanged eight-action actor.

Acquisition training uses the existing physical grasp/lift/safety reward.
Once qualified, staged training removes reach shaping during stable grasp and
enables existing seven-joint HOME terms. Loss of grasp restores acquisition.
The stage is used only to compute rewards, never to replace actor actions.
"""
import torch

VERSION = 'v7_acquire_first_then_exclusive_reach_HOME'


def compose(acquisition, reach, stable_hold, home_terms, mode):
    if mode not in ('acquire', 'staged'):
        raise ValueError('Unknown reward training stage: ' + str(mode))
    enabled = mode == 'staged'
    effective_home = {k: v if enabled else torch.zeros_like(v) for k, v in home_terms.items()}
    # Physical grasp/height/event/safety terms remain useful while carrying.
    # Reaching towards the original object location ceases once it is held.
    reach_removed = reach * stable_hold.to(reach.dtype) if enabled else torch.zeros_like(reach)
    result = acquisition - reach_removed + sum(effective_home.values())
    return result, effective_home, reach_removed
