"""Task reward refinements selected using frozen-checkpoint stage coverage."""
import torch

from paper_cup_env import CupNestingEnv


def reward_focus(report):
    counts = report['counts']
    minimum = max(1, report['episodes'] // 12)
    if counts['first_sustained_grasp'] < minimum:
        return 'approach_grasp'
    if counts['first_held_lift'] < minimum:
        return 'lift'
    if counts['first_insert_after_lift'] < minimum:
        return 'insertion'
    if counts['first_stable_success'] < minimum:
        return 'release'
    return None


def approach_bonus(offset, axis, scale, hold_steps, command):
    reach = torch.linalg.vector_norm(offset, dim=-1)
    span = torch.linalg.vector_norm(axis, dim=-1).clamp_min(.001)
    centered = torch.exp(-reach / .028)
    # Broad progress is useful before the fingers enter the original reach basin.
    transit = (1 - reach / .30).clamp(0, 1)
    horizontal_axis = (1 - axis[:, 2].abs() / span).clamp(0, 1)
    open_cmd = (1 - command.clamp(-1, 1)) * .5
    # Opening on approach and closing near the cup avoid rewarding early squeezing.
    open_transit = transit * open_cmd * (1 - centered)
    diam = .040 * scale
    aperture = torch.exp(-(span - diam - .010).abs() / .020)
    preshape = centered * horizontal_axis * aperture
    sustained = (hold_steps / 5).clamp(0, 1)
    return transit + .35 * open_transit + .65 * preshape + .75 * sustained


def install(focus, train_envs):
    original = CupNestingEnv.compute_dense_reward

    def reward(self, obs, action, info):
        base = original(self, obs, action, info)
        if self.num_envs != train_envs:
            return base
        held = info['pair'].float()
        if focus == 'approach_grasp':
            left = self.agent.finger1_pad.pose.p
            right = self.agent.finger2_pad.pose.p
            target = self.small_cup.pose.p.clone()
            scale = self.cup_parameters['small_cup']['scale']
            target[:, 2] += .040 * scale
            extra = approach_bonus(target - .5 * (left + right), left - right, scale,
                                   info['hold_steps'], action[:, -1])
        elif focus == 'lift':
            extra = 1.8 * held * (info['height_m'] / .045).clamp(0, 1)
        elif focus == 'insertion':
            center = (1 - info['xy_error_m'] / .095).clamp(0, 1)
            depth = (info['depth_m'] / .025).clamp(0, 1)
            extra = held * (1.0 * center + 1.3 * center * depth)
        elif focus == 'release':
            centered = (1 - info['xy_error_m'] / .025).clamp(0, 1)
            deep = (info['depth_m'] / .020).clamp(0, 1)
            supported = (info['cup_support_n'] / .025).clamp(0, 1)
            released = (1 - action[:, -1].clamp(-1, 1)) * .5
            extra = 2 * centered * deep * supported * released
        else:
            raise ValueError(focus)
        safe = ~(info['table_contact'] | info['receiver_contact'])
        shaped = (base + extra * safe).clamp(max=11.75)
        return torch.where(info['seated'] | info['success'], base, shaped)

    CupNestingEnv.compute_dense_reward = reward
