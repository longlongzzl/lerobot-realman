"""Use the original Stack reference PPO update and report real upper-phase exposure."""
import torch
from action_domain_training_bridge import Context as BaseContext, PROTOCOL, load_training_module


class Context(BaseContext):
    def __init__(self, spec, emit, save):
        super().__init__(spec, emit, save)
        self.observed_steps = 0
        self.released_steps = None
        self.supported_steps = None

    def observe(self, phase, u, action, info):
        super().observe(phase, u, action, info)
        if phase != 'train':
            return
        ready = u._released_lower.ready
        load = u.scene.get_pairwise_contact_forces(u.physical_a, u.physical_b).norm(dim=-1)
        supported = ready & info['phase_current'] & (load > .05)
        if self.released_steps is None:
            self.released_steps = torch.zeros((), dtype=torch.int64, device=ready.device)
            self.supported_steps = torch.zeros_like(self.released_steps)
        self.released_steps.add_(ready.sum())
        self.supported_steps.add_(supported.sum())
        self.observed_steps += ready.numel()

    def checkpoint_hook(self, agent, optimizer, it, args):
        if it == 3 or it % 82 == 0 or it == self.outer_end:
            assert args.gamma == .95 and args.gae_lambda == .95 and not args.finite_horizon_gae
            self.emit('RELEASE_EXPOSURE.jsonl', dict(iteration=it,model_step=it*12288,
                observed_post_control_steps=self.observed_steps,latched_post_control_steps=int(self.released_steps),
                latched_and_still_supported=int(self.supported_steps),gamma=args.gamma,gae_lambda=args.gae_lambda),append=True)
        return super().checkpoint_hook(agent, optimizer, it, args)
