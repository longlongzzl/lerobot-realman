"""Drawer-relative, bounded posture reward with no inward dead zone."""
import math
import torch


def posture_reward_terms(pad_pos, wrist_pos, outward_normal, handle_distance,
                         forbidden_contact, min_angle_deg=10., full_distance=.06,
                         fade_distance=.15, penalty_weight=6., bonus_weight=2.):
    delta = wrist_pos - pad_pos
    normal = outward_normal / outward_normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    signed = (delta * normal).sum(-1)
    fraction = (signed / delta.norm(dim=-1).clamp_min(1e-6)).clamp(-1., 1.)
    target = math.sin(math.radians(min_angle_deg))
    active = ((fade_distance-handle_distance)/(fade_distance-full_distance)).clamp(0., 1.)
    # Unlike the old 30-degree inward cap, every inward orientation can improve
    # its score continuously. Reaching the soft target removes the entire cost.
    violation = ((target-fraction)/(target+1.)).clamp(0., 1.)
    quality = (fraction/target).clamp(0., 1.)
    penalty = penalty_weight * active * violation
    # Near-handle approach also receives a small dense bonus. Its cap is below
    # the native grasp reward (4); holding a pose alone is not the task goal.
    bonus = bonus_weight * active * quality * (~forbidden_contact).float()
    return dict(wrist_outward_offset=signed, wrist_outward_fraction=fraction,
                wrist_posture_active=active, wrist_outward_ok=fraction >= target-1e-6,
                wrist_posture_quality=quality, wrist_posture_penalty_raw=penalty,
                wrist_posture_bonus_raw=bonus)
