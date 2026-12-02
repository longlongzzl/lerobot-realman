"""Dense pre-grasp feedback in the remote frame. A stationary empty hand has a cost everywhere."""
import torch
from side_grip import target_local_pad_height


def pregrasp_reward(x):
    scale = x['scale']
    along = x['mid_long'] / scale
    width = x['mid_width'] / scale
    pad_height = x['mid_up'] / scale
    outside_band = torch.relu(-along) + torch.relu(along - .044)
    planar = torch.hypot(outside_band, width)
    height_error = pad_height - target_local_pad_height(x)
    distance = torch.hypot(planar, height_error)
    jaw = x['jaw_align'].clamp(0., 1.)

    # Open during approach. Close to the measured sidewall span as the jaws
    # straddle the body and descend to its sides. No elevated hover waypoint.
    ready = torch.exp(-36. * planar - 30. * torch.relu(pad_height - .012)) * jaw.square()
    contact_span = .042 * scale + .011
    target_span = .101 + ready * (contact_span - .101)
    aperture_error = ((x['span'] - target_span).abs() / .045).clamp(max=1.5)
    near = torch.exp(-12. * distance)
    cost = .12 + 5.5 * distance.clamp(max=.8) + 1.3 * (1. - torch.exp(-24. * distance))
    cost = cost + near * (.65 * (1. - jaw) + .8 * aperture_error)
    return -cost
