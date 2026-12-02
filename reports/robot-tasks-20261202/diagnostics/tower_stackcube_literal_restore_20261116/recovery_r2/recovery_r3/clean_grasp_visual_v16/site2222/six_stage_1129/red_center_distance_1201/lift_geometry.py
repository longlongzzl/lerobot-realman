"""Read-only physical quality measure, never a training reward."""
import torch
def bottom_clearance(pose, half):
    q = pose.q / pose.q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    rz = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return pose.p[:, 2] - half * rz.abs().sum(-1)
