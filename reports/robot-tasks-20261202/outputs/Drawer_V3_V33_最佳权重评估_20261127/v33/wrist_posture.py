"""One bounded, drawer-relative posture cost; no state or task gates."""
import math
import torch


def outward_wrist_terms(pad_pos, wrist_pos, outward_normal, handle_distance,
                        min_outward_angle_deg=10.0, full_distance=0.06,
                        fade_distance=0.12, penalty_weight=2.0):
    """Prefer the physical gripper base on the outward side of the fingers.

    Dot products use the drawer's normal in world coordinates, so joint/world
    yaw never defines the desired direction. The angular target is a soft
    preference, not a hard orientation lock, clearance claim, or success gate.
    """
    offset = wrist_pos - pad_pos
    normal = outward_normal / outward_normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    signed_offset = (offset * normal).sum(dim=-1)
    outward_fraction = (signed_offset / offset.norm(dim=-1).clamp_min(1e-6)).clamp(-1., 1.)
    target = math.sin(math.radians(min_outward_angle_deg))
    # Smoothly ramp in only near the handle. No far-away pose incentive and no
    # positive bonus for oscillating across an orientation threshold.
    active = ((fade_distance - handle_distance) / (fade_distance - full_distance)).clamp(0., 1.)
    # A 30-degree inward component reaches the cap; stronger inward tilt does
    # not swamp the existing grasp/open reward. Correct outward poses cost 0.
    violation = ((target - outward_fraction) / (target + 0.5)).clamp(0., 1.)
    return {
        'wrist_outward_offset': signed_offset,
        'wrist_outward_fraction': outward_fraction,
        'wrist_posture_active': active,
        'wrist_outward_ok': outward_fraction >= target - 1e-6,
        'wrist_posture_penalty_raw': penalty_weight * active * violation,
    }
