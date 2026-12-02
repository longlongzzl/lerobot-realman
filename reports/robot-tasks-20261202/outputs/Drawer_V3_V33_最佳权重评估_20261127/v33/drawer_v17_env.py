"""V17 changes only the U-handle contact partition, including green corners."""
from pathlib import Path
from mani_skill.utils.registration import register_env
from drawer_v16_snapshot import (
    RM75OpenUpperDrawerV16Env, collision_costs, native_grasp_from_forces,
)


@register_env('RM75OpenUpperDrawer-v17', max_episode_steps=120)
class RM75OpenUpperDrawerV17Env(RM75OpenUpperDrawerV16Env):
    # Reward, min-force thresholds, grasp rule, controller and ROI unchanged.
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'
