"""Bind measured retry events to the single-policy training rollout."""

import torch

from pa_grasp_attempts import classify_attempts

PHYSICAL_FIELDS = {
    "bilateral": "grasp_bilateral_contact",
    "left_force": "left_object_contact_force",
    "right_force": "right_object_contact_force",
    "distance": "finger_center_distance",
    "height": "home_height",
    "table_contact": "touching_table",
    "grasp_streak": "grasp_hold_steps",
    "grasp": "grasp_ever",
    "lift": "lift_ever",
    "held": "home_valid_hold",
}


def grasp_frame(info, measured_jaw_q):
    """Copy only the detector inputs. Jaw travel comes from both physical roots."""
    assert measured_jaw_q.shape == (len(info["grasp_ever"]), 2)
    values = [info[name].float().reshape(-1, 1) for name in PHYSICAL_FIELDS.values()]
    values.append((measured_jaw_q.float() / .91).clamp(0, 1))
    frame = torch.cat(values, dim=1).detach().cpu()
    assert bool(torch.isfinite(frame).all())
    return frame


def classify_rollout(frames):
    """Return lane metrics and the causal pre-action retry mask."""
    assert len(frames) >= 2
    physical = torch.stack(frames).transpose(0, 1).tolist()
    controls = len(frames) - 1
    retries = torch.zeros(controls, len(physical), dtype=torch.bool)
    lanes = []
    for lane, history in enumerate(physical):
        rows = [
            dict(tick=tick, closed_fraction_both=values[-2:], **dict(zip(PHYSICAL_FIELDS, values)))
            for tick, values in enumerate(history)
        ]
        result = classify_attempts(rows)
        lanes.append(result)
        if result["attempts"]:
            failure = result["attempts"][0]["failure_tick"]
            if failure is not None:
                lift = result["successful_lift_tick"]
                retries[failure:lift, lane] = True
    return lanes, retries.flatten()


def retry_policy_weights(base, held, retry, multiplier):
    """Emphasize retry controls without changing the total weight of either hold group."""
    assert base.shape == held.shape == retry.shape
    weighted = torch.where(retry, base * multiplier, base)
    for group in (held, ~held):
        mass = base[group].sum()
        scale = mass / weighted[group].sum().clamp_min(torch.finfo(weighted.dtype).tiny)
        weighted[group] *= scale
    return weighted


@torch.no_grad()
def clear_critic_first_moment(optimizer):
    """Clear stale gradient momentum on a reward change and retain clocks and variance."""
    for values in optimizer.state.values():
        values["exp_avg"].zero_()

