"""Boolean failure rule and true-terminal value masking; no force weighting."""
import torch
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv


def qualify_success(native_success, native_once, forbidden_once):
    failed = forbidden_once.any(dim=0)
    return native_success & ~failed, native_once & ~failed, failed


def terminal_bootstrap(values, terminated):
    # A time-limit truncation can bootstrap; a collision failure cannot.
    return torch.where(terminated.bool(), torch.zeros_like(values), values)


def first_episode_mask(done, seen):
    """Count each evaluation start once, not repeated short failed retries."""
    return done.bool() & ~seen, seen | done.bool()


class StrictContactVectorEnv(ManiSkillVectorEnv):
    def __init__(self, *args, **kwargs):
        if kwargs.get('ignore_terminations', False):
            raise ValueError('V19 must honor collision terminations in train and eval')
        kwargs['ignore_terminations'] = False
        super().__init__(*args, **kwargs)

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)
        # Preserve the old full-horizon positive objective. Opening is not an
        # early exit, so a later forbidden contact must revoke earlier success.
        # The generic wrapper otherwise permanently ORs success_once to True.
        measured = info.get('final_info', info)
        if self.record_metrics:
            measured['episode']['success_once'] = measured['success_once'].clone()
            measured['episode']['fail_once'] = measured['forbidden_contact_once'].clone()
            self.success_once.copy_(info['success_once'])
            self.fail_once.copy_(info['forbidden_contact_once'])
        return obs, reward, terminated, truncated, info
