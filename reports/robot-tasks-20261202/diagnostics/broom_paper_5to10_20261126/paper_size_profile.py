"""Sweep paper sizes in metres and footprint-aware tabletop placement."""
DIAMETER_M = (0.05, 0.10)
ENV_ID = 'RM75SweepTableS2PaperDR510-v1'


def tabletop_xy(fraction, xy_bounds, center, half_xy, local_vertices, scales):
    """Map the existing two uniform draws into valid center positions at reset.

    Reset creates an identity paper pose. Shape-specific yaw is already baked
    into local_vertices; only lanes selected for this reset are passed here.
    """
    import torch
    xmin, xmax, ymin, ymax = xy_bounds
    low = fraction.new_tensor((xmin, ymin))
    high = fraction.new_tensor((xmax, ymax))
    origin = fraction.new_tensor(center[:2])
    half = fraction.new_tensor(half_xy)
    scale = scales.reshape(-1, 1)
    lower = torch.maximum(low, origin - half - local_vertices[:, :, :2].amin(1) * scale)
    upper = torch.minimum(high, origin + half - local_vertices[:, :, :2].amax(1) * scale)
    if torch.any(lower > upper):
        raise ValueError('Paper footprint has no supported center inside the reset region')
    return lower + fraction.clamp(0, 1) * (upper - lower)

