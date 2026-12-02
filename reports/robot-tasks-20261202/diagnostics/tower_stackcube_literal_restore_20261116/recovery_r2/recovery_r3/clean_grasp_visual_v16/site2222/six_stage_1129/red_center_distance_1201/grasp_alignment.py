"""Determine whether the opposed RM75 finger faces can close on an oriented cube."""
import torch


def rotation(q):
    """World rotation for SAPIEN's unit wxyz quaternion."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), -1).reshape(*q.shape[:-1], 3, 3)


def rotate(matrix, v):
    return (matrix @ v.unsqueeze(-1)).squeeze(-1)


def finger_face(pose, other, cube):
    # Dimensions in the Support_Link collision STL coordinate system, in metres.
    # Sample the distal contact patch, inside its rounded and serrated edges.
    axes = rotation(pose[..., 3:])
    origin = pose[..., :3]
    inward_positive = ((other[..., :3]-origin) * axes[..., :, 0]).sum(-1) > 0
    face_x = torch.where(inward_positive, -.017, -.0255)
    local = rotate(axes.transpose(-1, -2), cube-origin)
    pad = torch.stack((face_x, local[..., 1].clamp(.036, .058), local[..., 2].clamp(-.007, .007)), -1)
    nominal = torch.stack((face_x, torch.full_like(face_x,.051), torch.zeros_like(face_x)), -1)
    return origin + rotate(axes, pad), origin + rotate(axes, nominal)


def closing_measurement(left, right, cube, half):
    """Check the closing line against all three oriented cube slabs before contact."""
    center = cube[..., :3]
    a, ac = finger_face(left, right, center)
    b, bc = finger_face(right, left, center)
    local = rotation(cube[..., 3:]).transpose(-1, -2)
    start = rotate(local, a-center)
    line = rotate(local, b-a)
    span = line.norm(dim=-1).clamp_min(1e-6)
    direction = line/span.unsqueeze(-1)
    parallel = direction.abs() < 1e-6
    denom = torch.where(parallel, 1., direction)
    lo = (-half.unsqueeze(-1)-start)/denom
    hi = (half.unsqueeze(-1)-start)/denom
    entry = torch.where(parallel, -torch.inf, torch.minimum(lo,hi)).amax(-1)
    exit_ = torch.where(parallel, torch.inf, torch.maximum(lo,hi)).amin(-1)
    crosses = (~(parallel & (start.abs()>half.unsqueeze(-1))).any(-1)
               & (exit_-entry >= 1.5*half))
    # Opposed pads must span the cube, not merely aim at it from the same side.
    can_close = crosses & (entry >= -.001) & (exit_ <= span+.001)
    centered = crosses & (entry >= -.004) & (exit_ <= span+.004)
    return (ac + bc) * .5, can_close, centered


def closing_geometry(left, right, cube, half):
    center, can_close, centered = closing_measurement(left, right, cube, half)
    return (center - cube[..., :3]).norm(dim=-1), can_close, centered


