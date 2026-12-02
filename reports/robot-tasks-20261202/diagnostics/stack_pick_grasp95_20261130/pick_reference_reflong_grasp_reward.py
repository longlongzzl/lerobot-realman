"""Original E physical acquisition terms for the grasp-only task."""
import torch


def grasp_reward(info, tcp_distance, cube_height):
    pair = info['grasp_bilateral_contact'].float()
    lift = (cube_height / .04).clamp(0, 1)
    reach = 1 - torch.tanh(5 * tcp_distance)
    holding = pair * (2 + 3 * lift)
    events = 4 * info['grasp_event'].float() + 8 * info['lift_event'].float()
    base = reach + holding + events - 2 * info['touching_table'].float()
    return torch.nan_to_num(base, nan=0., posinf=0., neginf=0.)
