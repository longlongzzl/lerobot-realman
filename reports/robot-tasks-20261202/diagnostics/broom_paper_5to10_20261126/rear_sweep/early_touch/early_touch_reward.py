"""Optional first-contact charge for the rear-staging reward, in dense units."""
import torch

from rear_sweep_reward import install as install_rear


FIRST_TOUCH_COST = 5.0


def install(cls, shape_reward=True, *, approach_3d=True, edge_waypoint=True):
    install_rear(cls, shape_reward, approach_3d=approach_3d, edge_waypoint=edge_waypoint)
    if not shape_reward:
        return
    rear_reset = cls._initialize_episode
    rear_reward = cls.compute_dense_reward

    def reset(env, env_idx, options):
        rear_reset(env, env_idx, options)
        if not hasattr(env, '_early_broom_contact_paid'):
            env._early_broom_contact_paid = torch.zeros_like(env._terminal_paid)
            env._early_broom_contact_cost = torch.zeros_like(env._terminal_reward)
        env._early_broom_contact_paid[env_idx] = False
        env._early_broom_contact_cost[env_idx] = 0.

    def reward(env, obs, action, info):
        # Snapshot the phase before the rear ledger processes this control.
        fresh = env.elapsed_steps.reshape(-1).expand(env.num_envs) != env._terminal_step
        charge = (fresh & ~env._terminal_paid & ~env._rear_ledger.staged
                  & env._rear_raw_touch & ~env._early_broom_contact_paid)
        base = rear_reward(env, obs, action, info)
        env._early_broom_contact_paid |= charge
        env._early_broom_contact_cost = torch.where(
            fresh, FIRST_TOUCH_COST * charge.to(base.dtype), env._early_broom_contact_cost)
        env.reward_terms['early_broom_contact_cost'] = env._early_broom_contact_cost
        return base - env._early_broom_contact_cost

    cls._initialize_episode = reset
    cls.compute_dense_reward = reward
