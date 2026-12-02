"""Check equivalent mesh orientation after a reset using the object's body-frame vertices."""
import math
import torch


def check_orientation(report, before_pose, after_pose, vertices):
    # float64 avoids introducing a second single-precision rotation during audit.
    a = before_pose[:, 3:].double()
    b = after_pose[:, 3:].double()
    vertices = vertices.double()
    na, nb = a.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True)
    eps = torch.finfo(torch.float32).eps
    norm_error = max(float((na-1).abs().max()),float((nb-1).abs().max()))
    qa, qb = a / na.clamp_min(1e-12), b / nb.clamp_min(1e-12)
    qb = torch.where((qa*qb).sum(1,keepdim=True)<0, -qb, qb)
    def rotated(q):
        vector=q[:,None,1:].expand_as(vertices)
        cross=torch.cross(vector,vertices,dim=-1)
        return vertices + 2*(q[:,None,:1]*cross + torch.cross(vector,cross,dim=-1))
    displacement=(rotated(qa)-rotated(qb)).norm(dim=-1)
    largest=float(displacement.max())
    # Four float32 rounding units in local SI coordinates, independent of GPU scene spacing.
    bound=4*eps*max(1.,float(vertices.norm(dim=-1).max()))
    angle=float((4*torch.asin(((qa-qb).norm(dim=1)/2).clamp(0,1))).max())
    rigid=bool(torch.isfinite(displacement).all() and torch.isfinite(a).all() and torch.isfinite(b).all())
    original=report['passed']
    # Also bound the displacement of any point at the largest physical radius
    # in this batch, even if the measured vertices lie near the rotation axis.
    radius=max(1e-12,float(vertices.norm(dim=-1).max()))
    angle_bound=2*math.asin(min(1.,bound/(2*radius)))
    physical=(rigid and norm_error<=8*eps and largest<=bound and angle<=angle_bound)
    report.update(raw_component_check_passed=original, rotation_vertex_error_m=largest,
                  rotation_vertex_bound_m=bound, relative_rotation_rad=angle,
                  relative_rotation_bound_rad=angle_bound,raw_quaternion_norm_error=norm_error,
                  orientation_mesh_readback_passed=physical)
    report['passed'] = bool(physical and report['position_error_m']<=report['position_bound_m']
                            and report['joint_error_rad']<=report['joint_bound_rad']
                            and torch.isfinite(before_pose).all() and torch.isfinite(after_pose).all())
    return report

