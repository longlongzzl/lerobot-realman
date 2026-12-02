"""Upright bottle and cup layout on the fixed, rounded 430 x 240 mm desk."""
import math
import torch

DESK_HALF = (.215, .120)
CORNER_RADIUS = .025
EDGE_MARGIN = .003
BOTTLE_HALF = (.0275, .025)
CUP_RADIUS = .0415
MIN_GAP = .03


def rotate(xy, angle):
    c, s = torch.cos(angle), torch.sin(angle)
    x, y = xy.unbind(-1)
    return torch.stack((c*x-s*y, s*x+c*y), dim=-1)


def edge_clearance(xy):
    # Positive inside the tabletop boundary. Use a conservative rounded corner.
    q = xy.abs() - (xy.new_tensor(DESK_HALF) - CORNER_RADIUS)
    return CORNER_RADIUS - q.clamp_min(0).norm(dim=-1) - q.amax(dim=-1).clamp_max(0)


def placement_clearances(bottle, cup, bottle_angle):
    """Return bottle-to-edge, cup-to-edge, and object-to-object planar clearances."""
    hx, hy = BOTTLE_HALF
    corners = bottle.new_tensor([[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]])
    corners = bottle[:, None, :] + rotate(corners, bottle_angle[:, None])
    nearest = (rotate(cup-bottle, -bottle_angle).abs() - bottle.new_tensor(BOTTLE_HALF)).clamp_min(0)
    return edge_clearance(corners).amin(1), edge_clearance(cup)-CUP_RADIUS, nearest.norm(dim=-1)-CUP_RADIUS


def sample_poses(n, device, center, desk_yaw, support_z, random_yaw=True, generator=None):
    """Sample both centers jointly. Rejected pairs are redrawn on the same reset lane."""
    def uniform(shape):
        return 2*torch.rand(shape, device=device, generator=generator)-1

    bottle_yaw = uniform(n)*math.radians(15) if random_yaw else torch.zeros(n, device=device)
    cup_yaw = uniform(n)*math.pi if random_yaw else torch.zeros_like(bottle_yaw)
    local_angle = bottle_yaw - desk_yaw
    half = bottle_yaw.new_tensor(DESK_HALF)
    bottle = torch.empty((n,2), device=device)
    cup = torch.empty_like(bottle)
    ids = torch.arange(n, device=device)
    while ids.numel():
        b = uniform((len(ids),2))*half
        h = uniform((len(ids),2))*half
        eb, eh, gap = placement_clearances(b, h, local_angle[ids])
        ok = (eb >= EDGE_MARGIN) & (eh >= EDGE_MARGIN) & (gap >= MIN_GAP)
        accepted = ids[ok]
        bottle[accepted], cup[accepted] = b[ok], h[ok]
        ids = ids[~ok]

    def pose(xy, angle):
        xy = rotate(xy, xy.new_tensor(desk_yaw)) + xy.new_tensor(center)
        # Clear the raised fittings as well as the main support surface on reset.
        z = torch.full_like(angle, support_z+.0031)
        zero = torch.zeros_like(angle)
        quat = torch.stack(((angle/2).cos(), zero, zero, (angle/2).sin()), dim=-1)
        return torch.cat((xy,z[:,None]),dim=-1), quat

    bp,bq = pose(bottle,bottle_yaw)
    hp,hq = pose(cup,cup_yaw)
    return bp,bq,hp,hq

