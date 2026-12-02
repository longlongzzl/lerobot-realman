"""Score a jaw command against the crossbar geometry before the command executes."""
import torch
from torch.nn.functional import normalize


def arm_to_handle(wrist_matrix, handle_at_reset):
    # The fingertip midpoint at a 35 mm opening, fixed in the RM75 wrist frame.
    point = wrist_matrix[:, :3, 3] + .2136576 * wrist_matrix[:, :3, 2]
    return (point - handle_at_reset).norm(dim=1)


def approach_progress(best_distance, distance, eligible):
    """Reward a closer arm pose once, with extra credit inside the last 6 cm."""
    best = torch.where(eligible, torch.minimum(best_distance, distance), best_distance)
    gain = best_distance - best
    near_gain = best_distance.clamp(max=.06) - best.clamp(max=.06)
    return best, 15 * (gain + near_gain)


def retreat_adjustment(best_distance, previous_distance, distance, eligible):
    """Charge lost approach distance outside a 15 mm band. Refund it on recovery."""
    boundary = best_distance + .015
    before = (previous_distance - boundary).clamp_min(0)
    after = (distance - boundary).clamp_min(0)
    return torch.where(eligible, 8 * (before - after), 0.)


def closing_readiness(left, right, center, bar_axis, wrist):
    midpoint = (left + right) / 2
    jaw = normalize(left - right, dim=-1)
    # The pad reference is at the fingertip. A bar already inserted up to 26 mm
    # toward the palm can also be held by both fingers. Count depth only inward.
    inward = wrist - midpoint
    inward = normalize(inward - (inward * jaw).sum(-1, keepdim=True) * jaw, dim=-1)
    normal = inward - (inward * bar_axis).sum(-1, keepdim=True) * bar_axis
    depth = ((center - midpoint) * normal).sum(-1) / normal.square().sum(-1).clamp_min(1e-6)
    midpoint = midpoint + depth.clamp(0, .026).unsqueeze(-1) * inward
    along_bar = ((midpoint - center) * bar_axis).sum(-1)
    target = center + along_bar.unsqueeze(-1) * bar_axis
    offset = target - midpoint
    along_jaw = (offset * jaw).sum(-1)
    miss = (offset - along_jaw.unsqueeze(-1) * jaw).norm(dim=-1)
    # The projected bar must pass between the pads and away from the support posts.
    straddle_margin = (left - right).norm(dim=-1) / 2 - along_jaw.abs()
    inside_jaws = ((straddle_margin - .0028) / .003).clamp(0, 1)
    on_bar = ((.019 - along_bar.abs()) / .004).clamp(0, 1)
    over_bar = ((.010 - miss) / .004).clamp(0, 1)
    transverse = ((.65 - (jaw * bar_axis).sum(-1).abs()) / .20).clamp(0, 1)
    return inside_jaws * on_bar * over_bar * transverse


def premature_close_cost(readiness, absolute_command, measured_gap):
    # On this RM75 hand, a 0.735 rad drive target has a free-space pad gap of 30 mm.
    # The successful scripted approach holds 35 mm before squeezing the bar.
    drive = .455 * (1 + absolute_command.clamp(-1, 1))
    overclose_command = ((drive - .735) / (.91 - .735)).clamp(0, 1)
    too_narrow = ((.030 - measured_gap) / .019).clamp(0, 1)
    return (1 - readiness) * (.10 * overclose_command + .08 * too_narrow)

