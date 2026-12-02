from mani_skill.utils.registration import register_env

from drawer_v24_env import RM75OpenUpperDrawerV24Env
from physical import ROOT, read


@register_env('RM75H3CHighSidedDrawer-v0', max_episode_steps=320)
class H3CRoundedDrawer(RM75OpenUpperDrawerV24Env):
    DOOR_URDF = ROOT/'drawer_asset/drawer.urdf'
    handle_local_query = tuple(read('dimensions.json')['handle_query_m'])

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        for index in env_idx.cpu().tolist():
            for material in self._gray_materials[index]:
                material.set_base_color([.18,.19,.20,1.])
