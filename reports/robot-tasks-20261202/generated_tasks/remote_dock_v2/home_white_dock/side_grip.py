"""Physical side-grasp geometry used only by the reward and evaluation readback."""
import torch


def target_local_pad_height(x):
    # Closing the linkage lowers the pad reference points relative to the wrist.
    # At nominal scale the measured relative heights are +12 mm fully open
    # and -3 mm when the fingers hold both sidewalls.
    contact_span = .042 * x['scale'] + .011
    opening = ((x['span'] - contact_span) / (.101 - contact_span)).clamp(0., 1.)
    return -.003 + .015 * opening.pow(1.5)


def side_grip_quality(x):
    scale = x['scale']
    # Half the projected jaw span minus the midpoint offset is the distance to
    # the inside pad on the narrower of the two sides of the body centreline.
    side_coverage = (.5 * x['span'] * x['jaw_align'] - x['mid_width'].abs()) / scale
    coverage = ((side_coverage - .012) / .011).clamp(0., 1.)
    orientation = ((x['jaw_align'] - .60) / .35).clamp(0., 1.)
    height_error = (x['mid_up'] / scale + .003).abs()
    side_height = (1. - torch.relu(height_error - .006) / .012).clamp(0., 1.)
    return coverage * orientation * side_height


def excess_support_penalty(x):
    # Contact is the force norm, including friction. Penalize a press or drag
    # while the gripper touches the remote, with static tabletop weight as reference.
    relative_force = x['object_table'] / x['remote_weight_n']
    excess = torch.relu(relative_force - 1.5)
    return .8 * torch.log1p(excess).clamp(max=7.) * x['hand'].float()
