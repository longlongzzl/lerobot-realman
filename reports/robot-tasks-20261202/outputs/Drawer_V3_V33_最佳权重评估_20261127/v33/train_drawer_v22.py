"""V22 entry point. Importing/staging this file does not launch training."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import tyro
import drawer_v22_env
from drawer_ppo_v22 import PPOArgs, train


@dataclass
class Args:
    env_kwargs_json_path: str = str(Path(__file__).resolve().parent / 'drawer_env_config.json')
    ppo: PPOArgs = field(default_factory=PPOArgs)


def main(args):
    p = args.ppo
    p.env_id = 'RM75OpenUpperDrawer-v22'
    p.net_type = '4'; p.use_attn = 1; p.choice = 10; p.z_detach = 0
    p.critic_use_pi = 1; p.act_type = 1
    with open(args.env_kwargs_json_path, encoding='utf-8') as file:
        p.env_kwargs = json.load(file)
    train(p)


if __name__ == '__main__':
    main(tyro.cli(Args))
