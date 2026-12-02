"""Bristle translation paths around the paper's expanded bounding box, in metres."""
import torch

XY_CLEARANCE = .002
TOP_CLEARANCE = .004


def route_frame(paper, offsets, direction, sideways, rotation, waypoint):
    # A point path for the bristle origin is equivalent to translating its entire
    # fixed-orientation box around the paper inflated by the opposing brush support.
    axes = torch.stack((direction, sideways), dim=1)
    projected = offsets[:, :, :2] @ axes.transpose(1, 2)
    brush_axes = axes @ rotation[:, :2, :]
    half = rotation.new_tensor([.055, .0035, .018])
    half_xy = (brush_axes.abs() * half).sum(-1)
    center = .018 * brush_axes[:, :, 2]
    low = projected.amin(1) - center - half_xy - XY_CLEARANCE
    high = projected.amax(1) - center + half_xy + XY_CLEARANCE
    lowest = .018 * rotation[:, 2, 2] - (rotation[:, 2, :].abs() * half).sum(-1)
    roof = offsets[:, :, 2].amax(1) - lowest + TOP_CLEARANCE
    frame = (paper, axes, low, high, roof)
    return frame, coordinates(waypoint, frame)


def coordinates(world, frame):
    origin, axes, _, _, _ = frame
    relative = world - origin
    xy = (axes @ relative[:, :2, None]).squeeze(-1)
    return torch.cat((xy, relative[:, 2:]), dim=-1)


def intersects(start, end, low, high, roof):
    # The lower face is below the table. A segment on a padded face is clear.
    a = torch.cat((low, torch.full_like(roof[:, None], -1e6)), dim=-1) + 1e-6
    b = torch.cat((high, roof[:, None]), dim=-1) - 1e-6
    v = end - start
    parallel = v.abs() < 1e-9
    v = torch.where(parallel, torch.ones_like(v), v)
    t0, t1 = (a-start)/v, (b-start)/v
    enter = torch.where(parallel, -torch.inf, torch.minimum(t0,t1)).amax(-1).clamp_min(0)
    leave = torch.where(parallel, torch.inf, torch.maximum(t0,t1)).amin(-1).clamp_max(1)
    clear_axis = (parallel & ((start <= a) | (start >= b))).any(-1)
    return (enter < leave) & ~clear_axis


def route_length(start, goal, frame):
    """Shortest among a clear straight segment and three planar detours.

    Side and top routes may vary the third coordinate along their entire length.
    Bounds and goal are held fixed when comparing two successive positions.
    """
    _, _, low, high, roof = frame
    direct = torch.linalg.vector_norm(start-goal, dim=-1)
    blocked = intersects(start, goal, low, high, roof)
    # Each lane has one column per free side: left, right, above.
    escape = torch.stack((-low[:, 1], high[:, 1], roof), dim=-1)
    su = torch.stack((-start[:, 1], start[:, 1], start[:, 2]), dim=-1)
    gu = torch.stack((-goal[:, 1], goal[:, 1], goal[:, 2]), dim=-1)
    free = (start - goal)[:, [2, 2, 1]]
    rear, front = low[:, :1], high[:, :1]
    sx = start[:, :1]
    gx = goal[:, :1]
    # The staging goal is behind the rear face. From in front, go via
    # both rims. From above/beside the box, the rear rim alone is visible.
    via_rear = torch.hypot(sx-rear, su-escape)
    via_front = torch.hypot(sx-front, su-escape) + (front-rear)
    visible_rear = (su >= escape) | (sx <= rear)
    reachable = visible_rear | (sx >= front)
    approach = torch.where(visible_rear, via_rear, via_front)
    planar = approach + torch.hypot(gx-rear, gu-escape)
    detours = torch.hypot(planar, free)
    best = torch.where(reachable, detours, torch.inf).amin(-1)
    # Points inside the inflated volume receive no progress and never set a
    # new approach record. Return a finite diagnostic distance there.
    return torch.where(blocked & torch.isfinite(best), best, direct)

