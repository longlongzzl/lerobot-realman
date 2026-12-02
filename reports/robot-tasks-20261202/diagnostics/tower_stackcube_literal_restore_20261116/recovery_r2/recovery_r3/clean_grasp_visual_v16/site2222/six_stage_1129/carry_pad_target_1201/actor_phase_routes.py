"""Add the public lower-stack handoff bit to the actor mean path.

The phase value comes from the already supplied full critic observation. It is
copied into a detached one-column feature before the actor forward pass. The
critic path and the environment physics remain unchanged.
"""
import weakref

import torch
from torch import nn
from torch.nn import functional as F


PHASE_INDEX = 28
PRIVATE_SIZE = 30


def with_actor_phase(parent):
    if getattr(parent, "uses_phase_handoff", False):
        return parent

    class TowerActorWithPhase(parent):
        uses_phase_handoff = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            first = self.actor_mean[0]
            if not isinstance(first, nn.Linear):
                raise TypeError("Expected an affine policy input layer")
            self.phase_to_actor = nn.Parameter(
                first.weight.new_zeros(first.out_features, 1)
            )
            self._actor_phase = None
            owner = weakref.ref(self)

            def add_phase_input(module, inputs, hidden):
                agent = owner()
                phase = agent._actor_phase
                if phase is None:
                    raise RuntimeError("actor phase was not set before policy forward")
                if phase.ndim != 2 or phase.shape[1] != 1:
                    raise ValueError("actor phase must be shaped [batch, 1]")
                if phase.shape[0] != hidden.shape[0]:
                    raise ValueError("actor phase and actor batch mismatch")
                return hidden + F.linear(phase.to(hidden.dtype), agent.phase_to_actor)

            first.register_forward_hook(add_phase_input)

        def _run_with_phase(self, private_state, fn):
            if private_state is None:
                raise ValueError("full private state is required for phase handoff")
            if private_state.ndim != 2 or private_state.shape[1] != PRIVATE_SIZE:
                raise ValueError("expected full private state with 30 columns")
            prior = self._actor_phase
            self._actor_phase = private_state[:, PHASE_INDEX:PHASE_INDEX + 1].detach()
            try:
                return fn()
            finally:
                self._actor_phase = prior

        def get_action(self, x, private_state, deterministic=False, alpha=0.0):
            return self._run_with_phase(
                private_state,
                lambda: super(TowerActorWithPhase, self).get_action(
                    x, private_state, deterministic=deterministic, alpha=alpha
                ),
            )

        def get_action_and_value(
            self,
            x,
            action=None,
            x_next=None,
            done=None,
            private_obs=None,
            org_x=None,
            alpha=0.0,
            adv=None,
        ):
            return self._run_with_phase(
                private_obs,
                lambda: super(TowerActorWithPhase, self).get_action_and_value(
                    x,
                    action=action,
                    x_next=x_next,
                    done=done,
                    private_obs=private_obs,
                    org_x=org_x,
                    alpha=alpha,
                    adv=adv,
                ),
            )

    return TowerActorWithPhase
