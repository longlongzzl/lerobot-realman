"""V42 pilot: dense release guidance inside the high-lateral-load window."""
from pathlib import Path
import torch
from mani_skill.utils.registration import register_env
from drawer_v41_snapshot import RM75OpenUpperDrawerV24Env as V41


@register_env('RM75OpenUpperDrawer-v24', max_episode_steps=120)
class RM75OpenUpperDrawerV24Env(V41):
    DOOR_URDF = Path(__file__).resolve().parent / 'drawer_asset' / 'drawer.urdf'

    # V41's event reward remains; make staying closed after a trigger more costly.
    high_load_hold_cost_raw = 0.60
    release_gap_m = 0.032
    release_command_reward_raw = 0.35
    release_gap_reward_raw = 0.25
    release_progress_reward_raw = 2.0

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        n = self.num_envs
        for name in ('_release_start_gap', '_release_best_gap'):
            if not hasattr(self, name):
                setattr(self, name, torch.zeros(n, device=self.device))
            getattr(self, name)[env_idx] = 0.0

    def compute_dense_reward(self, obs, action, info):
        base = super().compute_dense_reward(obs, action, info)
        gap = self._finger_gap()
        trigger = info['lateral_release_trigger']
        armed = info['lateral_release_window']
        candidate_paid = self._release_candidate_paid

        start_gap = torch.where(trigger, gap, self._release_start_gap)
        best_gap = torch.where(trigger, gap, self._release_best_gap)
        increment = (
            (gap - best_gap).clamp(0.0, 0.014)
            * armed.float()
            * (~candidate_paid).float()
        )
        self._release_start_gap = torch.where(armed, start_gap, self._release_start_gap)
        self._release_best_gap = torch.where(
            armed, torch.maximum(best_gap, gap), self._release_best_gap
        )

        # The action convention is positive=close, negative=open. Reward an
        # opening command only after the force-triggered window is armed.
        open_command = ((-action[..., -1] - 0.05) / 0.95).clamp(0.0, 1.0)
        command_bonus = (
            self.release_command_reward_raw
            * open_command
            * armed.float()
            * (~candidate_paid).float()
        )
        gap_quality = ((gap - start_gap) / 0.012).clamp(0.0, 1.0)
        gap_bonus = (
            self.release_gap_reward_raw
            * gap_quality
            * armed.float()
            * (~candidate_paid).float()
        )
        progress_bonus = self.release_progress_reward_raw * increment / 0.014
        reward = base + command_bonus + gap_bonus + progress_bonus
        info.update(
            release_gap_start_m=start_gap,
            release_gap_best_m=self._release_best_gap.clone(),
            release_open_command_quality=open_command,
            reward_release_command_raw=command_bonus,
            reward_release_gap_raw=gap_bonus,
            reward_release_gap_progress_raw=progress_bonus,
            reward_v42_final_raw=reward,
        )
        return reward
