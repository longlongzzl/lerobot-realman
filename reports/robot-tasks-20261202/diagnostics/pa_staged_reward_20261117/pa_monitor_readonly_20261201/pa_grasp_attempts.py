"""Audit distinct grasp attempts until the first qualified lift."""

from statistics import median

NEAR_M = .06
TABLE_HEIGHT_M = .01
CONTACT_FORCE_N = .01
EMPTY_CLOSED_FRACTION = .8
CLOSE_RESTART_FRACTION = .07
REOPEN_FRACTION = .10
EMPTY_STEPS = 5
SEPARATION_STEPS = 3


def classify_attempts(rows):
    """Use measured jaw travel and physical contact through an uninterrupted episode."""
    attempts = []
    active = None
    q_first = rows[0]["closed_fraction_both"]
    open_reference = q_first.copy()
    reopened_tick = None
    reopen_frames = 0
    lift_tick = None
    for row in rows[1:]:
        tick = row["tick"]
        q = row["closed_fraction_both"]
        pair = row["bilateral"]
        contact = max(row["left_force"], row["right_force"]) >= CONTACT_FORCE_N
        near = row["distance"] <= NEAR_M
        stable_grasp = row["grasp_streak"] >= 3
        empty_closed = near and not contact and not pair and not row["table_contact"]
        empty_closed = empty_closed and row["height"] <= TABLE_HEIGHT_M and min(q) >= EMPTY_CLOSED_FRACTION

        if not attempts or reopened_tick is not None:
            open_reference = [min(a, b) for a, b in zip(open_reference, q)]
        closing = min(a - b for a, b in zip(q, open_reference)) >= CLOSE_RESTART_FRACTION
        approaching_closed = not attempts and near and min(q) >= EMPTY_CLOSED_FRACTION
        if active is None and (pair or ((near or contact) and closing) or approaching_closed):
            active = dict(index=len(attempts) + 1, start_tick=tick, reopened_tick=reopened_tick,
                          grasp_tick=None, lift_tick=None, failure_tick=None, failure=None)
            attempts.append(active)
            peak = q.copy()
            empty_frames = 0
            separated_frames = 0
            reopened_tick = None

        if active is not None:
            if stable_grasp and active["grasp_tick"] is None:
                active["grasp_tick"] = tick
            if row["lift"]:
                active["lift_tick"] = tick
                lift_tick = tick
                break
            peak = [max(a, b) for a, b in zip(peak, q)]
            empty_frames = empty_frames + 1 if empty_closed else 0
            separated_frames = separated_frames + 1 if not pair else 0

            if active["failure_tick"] is None:
                if active["grasp_tick"] is not None and separated_frames >= SEPARATION_STEPS:
                    active["failure"] = "lost_before_lift"
                elif active["grasp_tick"] is None and empty_frames >= EMPTY_STEPS:
                    active["failure"] = "empty_close"
                if active["failure"] is not None:
                    active["failure_tick"] = tick

            opening = min(a - b for a, b in zip(peak, q)) >= REOPEN_FRACTION
            reopen_frames = reopen_frames + 1 if opening and not contact and not pair else 0
            if reopen_frames >= 2:
                if active["failure_tick"] is None:
                    active["failure_tick"] = tick
                    active["failure"] = "abandoned_before_lift"
                reopened_tick = tick
                active["release_tick"] = tick
                open_reference = q.copy()
                active = None
                reopen_frames = 0
        elif row["lift"]:
            raise AssertionError("qualified lift without a physical attempt")

    first = attempts[0] if attempts else None
    recovered = bool(lift_tick is not None and len(attempts) > 1)
    return dict(
        attempts=attempts,
        first_attempt_lift=bool(first and first["lift_tick"] is not None),
        verified_first_failure=bool(first and first["failure_tick"] is not None and first["lift_tick"] is None),
        reopened_after_failure=bool(first and first.get("release_tick") is not None),
        reclosed_after_failure=len(attempts) > 1,
        regrasped_after_failure=any(a["grasp_tick"] is not None for a in attempts[1:]),
        stable_lift_after_retry=recovered,
        successful_lift_tick=lift_tick,
        ever_grasp=rows[-1]["grasp"],
        ever_lift=rows[-1]["lift"],
        hold_end=rows[-1]["held"],
    )


def summarize(episodes):
    keys = ("ever_grasp", "ever_lift", "hold_end", "first_attempt_lift", "verified_first_failure",
            "reopened_after_failure", "reclosed_after_failure", "regrasped_after_failure",
            "stable_lift_after_retry")
    result = {key: sum(row[key] for row in episodes) for key in keys}
    result["episodes"] = len(episodes)
    result["no_monitored_attempt"] = sum(not row["attempts"] for row in episodes)
    result["first_attempt_unresolved"] = sum(
        bool(row["attempts"]) and not row["verified_first_failure"] and not row["first_attempt_lift"]
        for row in episodes
    )
    result["first_failure_by_reason"] = {
        why: sum(row["verified_first_failure"] and row["attempts"][0]["failure"] == why for row in episodes)
        for why in ("empty_close", "lost_before_lift", "abandoned_before_lift")
    }
    times = [row["successful_lift_tick"] for row in episodes if row["stable_lift_after_retry"]]
    result["median_retry_success_tick"] = median(times) if times else None
    assert result["first_attempt_lift"] + result["stable_lift_after_retry"] == result["ever_lift"]
    return result


