"""Same network/PPO and corrected bootstrap, with complete 120-step episodes."""
from dataclasses import dataclass
import torch
import drawer_ppo_impl_v24 as _base


@dataclass
class PPOArgs(_base.PPOArgs):
    # GT-only first 20%, linear mask transition for 60%, prediction-only last 20%.
    alpha: float = 0.2
    end_alpha: float = 0.2
    total_timesteps: int = 3_000_000
    learning_rate: float = 1e-5
    num_envs: int = 512
    num_eval_envs: int = 32
    partial_reset: bool = False
    eval_partial_reset: bool = False
    reconfiguration_freq: int = 0
    eval_reconfiguration_freq: int = 0
    num_steps: int = 80
    num_eval_steps: int = 120
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 4
    eval_freq: int = 25
    target_kl: float = 0.03
    ent_coef: float = 5e-4
    physical_success_floor: float = -1.0


_base_get_infos = _base.get_infos
def get_infos(env_id, infos):
    if env_id == 'RM75OpenUpperDrawer-v24':
        return torch.cat([infos['tcp_pos'], infos['handle_pos'],
                          infos['drawer_extension'].unsqueeze(-1),
                          infos['drawer_velocity'].unsqueeze(-1),
                          infos['handle_grasped'].float().unsqueeze(-1)], dim=-1)
    return _base_get_infos(env_id, infos)


_base.get_infos = get_infos
Agent = _base.Agent


def train(args):
    if not (0 <= args.alpha < 1 and 0 <= args.end_alpha < 1
            and args.alpha + args.end_alpha < 1):
        raise ValueError('ROI warmup fractions must be nonnegative with sum < 1')
    if args.partial_reset or args.eval_partial_reset:
        raise ValueError('V24 uses full episodes in both training and evaluation')
    if args.num_eval_steps < 120:
        raise ValueError('V24 evaluation must cover the full 120-step horizon')
    return _base.train(args)
