"""Directional capture credit for Stack before its existing transport and HOME phases."""
import torch


def capture_alignment(pad_center, pad_axis, cube_center, cube_half_size):
    delta = cube_center - pad_center
    axial = (delta * pad_axis).sum(-1)
    radial = (delta - axial[:, None] * pad_axis).norm(dim=-1)
    # A smaller cube needs better centering between the jaws. Off-axis
    # positions (above, below or in front of the pads) lose credit smoothly.
    centered = (1 - axial.abs() / (cube_half_size + .009)).clamp(0, 1)
    in_pad_plane = (1 - radial / .028).clamp(0, 1)
    return centered * in_pad_plane


def capture_credit(alignment, closure, clearance, info):
    clean = info["is_cubeA_grasped"] & ~info["touching_table"]
    acquisition = ~(info["touching_table"] | info["cubeA_on_cubeB"] | info["release_ready"])
    open_vs_closed = alignment * (.25 + .85 * closure)
    hold_and_lift = .8 + .65 * (clearance / .04).clamp(0, 1)
    return acquisition.to(alignment.dtype) * torch.where(clean, hold_and_lift, open_vs_closed)
