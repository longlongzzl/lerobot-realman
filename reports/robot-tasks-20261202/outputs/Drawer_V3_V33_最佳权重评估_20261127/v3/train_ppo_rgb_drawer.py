"""Training entry point for the two-ROI upper-drawer task."""
from dataclasses import dataclass, field
import json
from typing import Optional

import tyro

# Explicit import registers the environment even if __init__.py is not patched.
from mani_skill.envs.tasks.digital_twins.so101_arm_with_two_cameras import RM75_open_upper_drawer  # noqa: F401
from lerobot_sim2real.rl.ppo_rgb_drawer import PPOArgs, train


@dataclass
class Args:
    env_id: str = "RM75OpenUpperDrawer-v1"
    env_kwargs_json_path: Optional[str] = None
    ppo: PPOArgs = field(default_factory=PPOArgs)
    net_type: str = "4"
    use_attn: int = 1
    choice: int = 10
    z_detach: int = 0
    critic_use_pi: int = 1
    act_type: int = 1


def main(args: Args):
    if args.env_id != "RM75OpenUpperDrawer-v1":
        raise ValueError("This launcher is dedicated to RM75OpenUpperDrawer-v1")
    args.ppo.env_id = args.env_id
    args.ppo.net_type = args.net_type
    args.ppo.use_attn = args.use_attn
    args.ppo.choice = args.choice
    args.ppo.z_detach = args.z_detach
    args.ppo.critic_use_pi = args.critic_use_pi
    args.ppo.act_type = args.act_type
    if args.env_kwargs_json_path:
        with open(args.env_kwargs_json_path, "r", encoding="utf-8") as f:
            args.ppo.env_kwargs = json.load(f)
    train(args=args.ppo)


if __name__ == "__main__":
    main(tyro.cli(Args))

