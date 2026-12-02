"""Two-ROI PPO adapter for RM75OpenUpperDrawer-v1.

The network/training implementation is intentionally shared with the proven
OpenDoor V38 trainer.  This adapter adds only the drawer privileged-state
layout and leaves the ROI discovery path dynamic (gripper, handle).
"""
from dataclasses import dataclass
import torch

from lerobot_sim2real.rl import ppo_rgb_drawer_impl as _base


@dataclass
class PPOArgs(_base.PPOArgs):
    total_timesteps: int = 50_000_000
    learning_rate: float = 1e-4
    num_envs: int = 512
    num_eval_envs: int = 32
    # Match the proven OpenDoor launch mode: synchronized full resets avoid
    # ManiSkill's partial-reset ``final_private_state=None`` path.
    partial_reset: bool = False
    eval_partial_reset: bool = False
    num_steps: int = 80
    num_eval_steps: int = 120
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 4
    eval_freq: int = 25
    target_kl: float = 0.05
    ent_coef: float = 5e-4


_base_get_infos = _base.get_infos


def get_infos(env_id, infos):
    if env_id == "RM75OpenUpperDrawer-v1":
        return torch.cat(
            [
                infos["tcp_pos"],
                infos["handle_pos"],
                infos["drawer_extension"].unsqueeze(-1),
                infos["drawer_velocity"].unsqueeze(-1),
                infos["handle_grasped"].float().unsqueeze(-1),
            ],
            dim=-1,
        )
    return _base_get_infos(env_id, infos)


# train() resolves get_infos in the implementation module's globals.
_base.get_infos = get_infos
train = _base.train
Agent = _base.Agent
