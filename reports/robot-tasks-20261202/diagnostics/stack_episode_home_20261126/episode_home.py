"""Episode HOME targets and the stable-release reward for Stack."""
import hashlib
import json

import torch


def read_placed_home(path, bank, device):
    sources = json.loads(path.with_name("PLACED_HOME_TARGETS.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != sources["bank_sha256"]:
        raise ValueError("HOME targets do not match the placement bank")
    def identity(row):
        return (row["seed"], row["lane"], row["t"])

    source_rows = sources["rows"]
    if [identity(row) for row in source_rows] != [identity(row) for row in bank["provenance"]]:
        raise ValueError("HOME targets do not match the placement rows")
    goals = torch.tensor([row["q_home"] for row in source_rows], device=device, dtype=bank["arm"].dtype)
    lo, hi = bank["arm_limits"].unbind(-1)
    if (goals.shape != bank["arm"].shape or not bool(torch.isfinite(goals).all())
            or not bool(((lo <= goals) & (goals <= hi)).all())):
        raise ValueError("Invalid seven-joint HOME target")
    return goals


def stable_home_reward(mean_abs_joint_error, touching_table):
    # Keep the bonus for reaching stable release, and pay for each step toward HOME.
    return 8 - mean_abs_joint_error - 2 * touching_table.to(mean_abs_joint_error.dtype)
