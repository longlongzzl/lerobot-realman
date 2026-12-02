"""Recompute fixed-HOME terminal and continuous carrying from the archived 22 evaluation.
Usage: python audit_gold.py PATH_TO_REFLONG_FOLDER [--summary FINAL_SUMMARY] [--output NEW_FILE]
Reads summary.json and eval_<seed>/evaluations_trace_1.json. Requires only Python.
"""
import argparse
import hashlib
import json
from pathlib import Path

GOLD = "0536c20757dc0cc8fa38b0d3b97a0bbe224de9999c8ba26ae4102448dfc24b30"


def through_end(trigger, condition):
    first = next((step for step, value in enumerate(trigger) if value), None)
    return first is not None and all(condition[first:])


def count_trace(path, expected_end):
    frames = json.loads(path.read_bytes())
    fields = ("home_valid_hold", "lift_ever", "grasp_ever", "grasp_bilateral_contact",
              "home_current", "home_error", "home_speed")
    if len(frames) != 320 or not all(len(f[k]) == 32 for f in frames for k in fields):
        raise ValueError(f"Unexpected trace shape: {path}")
    end = frames[-1]["home_current"]
    if sum(end) != expected_end:
        raise ValueError(f"Terminal counts differ: {path}")
    carried = 0
    contact = 0
    for lane in range(32):
        streak = 0
        for frame in frames:
            qualifies = (frame["home_valid_hold"][lane] and frame["home_error"][lane] < 0.2
                         and frame["home_speed"][lane] < 0.2)
            streak = streak + 1 if qualifies else 0
            if (streak >= 10) != frame["home_current"][lane]:
                raise ValueError(f"Strict HOME replay mismatch: {path}, lane {lane}")
        if end[lane]:
            valid = [f["home_valid_hold"][lane] for f in frames]
            lift = [f["lift_ever"][lane] for f in frames]
            grasp = [f["grasp_ever"][lane] for f in frames]
            bilateral = [f["grasp_bilateral_contact"][lane] for f in frames]
            carried += through_end(lift, valid)
            contact += through_end(grasp, bilateral)
    return {
        "episodes": 32, "strict_at_end": sum(end),
        "uninterrupted_valid_hold_from_first_lift_and_strict_end": carried,
        "uninterrupted_bilateral_from_first_grasp_and_strict_end": contact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reflong", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path, help="Override an early summary.json with the final eight-seed receipt.")
    args = parser.parse_args()
    summary_path = args.summary or args.reflong / "summary.json"
    summary = json.loads(summary_path.read_bytes())
    original = summary["seeds"]
    if (summary["checkpoint_sha256"] != GOLD or summary["complete"] is not True
            or [r["seed"] for r in original] != list(range(20261010, 20261018))):
        raise ValueError("Expected the complete, eight-seed SHA0536 recovery summary.")
    results, missing = [], []
    for row in original:
        metrics = row["metrics"]
        if (row["code"] != 0 or metrics["n"] != 32 or metrics["phase"] != "final_fixed"
                or metrics["intervention"] is not False or metrics["intervention_count"] != 0):
            raise ValueError(f"Unexpected evaluation metadata for {row['seed']}")
        seed = row["seed"]
        expected = metrics["counts"]["home_current"]
        path = args.reflong / f"eval_{seed}" / "evaluations_trace_1.json"
        if not path.exists():
            missing.append({"seed": seed, "strict_at_end_from_summary": expected})
            continue
        counts = count_trace(path, expected)
        results.append(dict(seed=seed, trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            counts=counts))
    if not results:
        raise ValueError("No per-frame traces present.")
    totals = {key: sum(r["counts"][key] for r in results) for key in results[0]["counts"]}
    full_end = sum(r["metrics"]["counts"]["home_current"] for r in original)
    if full_end != summary["totals"]["home_current"]:
        raise ValueError("Summary totals disagree.")
    report = {
        "checkpoint_sha256": GOLD, "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "scope": "archived 20 Hz simulator control frames",
        "historical_summary": {"episodes": 32 * len(original), "strict_at_end": full_end},
        "traces_available": totals, "missing_traces": missing, "seeds": results,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
