"""Episode peak bristle-height cost for the held-broom task, in raw reward units."""
import torch

from terminal_sweep_reward import install as install_terminal

FREE_HEIGHT_M = 0.20
FULL_COST_HEIGHT_M = 0.45
MAX_HEIGHT_COST = 55.0


def bristle_height_m(position_z, rotation_z_row, desk_top_z):
    """Lowest point of the native bristle box relative to the tabletop."""
    xx, yy, zz = rotation_z_row.unbind(-1)
    return position_z - 0.055 * xx.abs() - 0.0035 * yy.abs() + (0.036 * zz).clamp_max(0) - desk_top_z


def cost_at_height(height):
    fraction = (height - FREE_HEIGHT_M) / (FULL_COST_HEIGHT_M - FREE_HEIGHT_M)
    return MAX_HEIGHT_COST * fraction.clamp(0, 1)


def install(cls):
    """Extend the native terminal payment, including lane resets and repeated reward queries."""
    install_terminal(cls)
    reset_terminal = cls._initialize_episode
    terminal_reward = cls.compute_dense_reward

    def reset(self, env_idx, options):
        reset_terminal(self, env_idx, options)
        if not hasattr(self, '_brush_peak_cost'):
            self._brush_peak_cost = torch.zeros_like(self._terminal_reward)
            self._brush_height_charge = torch.zeros_like(self._terminal_reward)
        self._brush_peak_cost[env_idx] = 0
        self._brush_height_charge[env_idx] = 0

    def reward(self, obs, action, info):
        fresh = self.elapsed_steps.reshape(-1).expand(self.num_envs) != self._terminal_step
        active = fresh & ~self._terminal_paid
        terminal = terminal_reward(self, obs, action, info)
        # The native ledger reuses its dictionary and sums all its *_cost fields.
        # Keep outer reward diagnostics visible without feeding them back into that ledger.
        self.reward_terms = dict(self.reward_terms)
        transform = self.broom.pose.to_transformation_matrix()
        height = bristle_height_m(transform[:, 2, 3], transform[:, 2, :3], self.layout['desk_top_z'])
        next_peak = torch.where(active, torch.maximum(self._brush_peak_cost, cost_at_height(height)), self._brush_peak_cost)
        self._brush_height_charge = torch.where(fresh, next_peak - self._brush_peak_cost, self._brush_height_charge)
        self._brush_peak_cost = next_peak
        self.reward_terms.update(bristle_height_m=height, brush_height_charge=self._brush_height_charge,
                                 brush_peak_cost=next_peak)
        return terminal - self._brush_height_charge

    cls._initialize_episode = reset
    cls.compute_dense_reward = reward
