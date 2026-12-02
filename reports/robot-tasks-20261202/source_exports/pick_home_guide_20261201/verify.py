"""Offline regression checks. Requires numpy and torch, no simulation or network."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adapter_base import PARENT_SHA, verify_file
from controller import CarryHome
from score import cube_bottom_height, score_episode

ROOT = Path(__file__).resolve().parent
PROJECT = Path("D:/codex_project/机器人")
DEFAULT_PARENT = PROJECT / "diagnostics/pick_home_joint_study_20261201/parent_full_hold.pt"
DEFAULT_GOLD = PROJECT / "diagnostics/latency_review_20261030/roi_cause_audit/reflong_std_20261025/latest_ckpt.pt"
GOLD_SHA = "0536c20757dc0cc8fa38b0d3b97a0bbe224de9999c8ba26ae4102448dfc24b30"


def replay_original():
    with np.load(ROOT / "reference_frames.npz") as data:
        home, frames, expected, latched = (torch.from_numpy(data[k]) for k in ("home", "frames", "expected", "latched"))
    ctrl = CarryHome(mode="original")
    ctrl.reset(home)
    for frame, action, switches in zip(frames, expected, latched):
        result = ctrl.step(frame[:, 14:22], frame[:, :7], frame[:, 7:14], frame[:, 22], frame[:, 23])
        torch.testing.assert_close(result, action, atol=1e-6, rtol=0)
        assert torch.equal(ctrl.on, switches)
    assert latched.any() and (~latched).any()
    mask = torch.tensor([True, False, True, False])
    ctrl.reset(home, lanes=mask)
    assert not ctrl.on[mask].any() and ctrl.on[~mask].all()
    return {"compared_actions": int(len(home) * len(frames)), "active_actions": int(latched.sum())}


def check_reference_tracking():
    # Pure command integration. Physical q is deliberately held constant.
    ctrl = CarryHome(mode="catchup")
    home = torch.zeros((2, 7))
    ctrl.reset(home)
    measured = torch.tensor([[0.7, -0.4, 0.2, -0.6, 0.15, 0.8, 0.35],
                             [0.1, 0.3, -0.1, 0.45, 0.4, -0.1, -0.3]])
    drive = measured.clone()
    drive[:, 3] -= torch.tensor([0.78, 0.2])
    ctrl.adapter.ready = lambda x: torch.ones(len(x), dtype=torch.bool)
    parent = torch.zeros(2, 8)
    started_at = [None, None]
    samples = []
    for tick in range(180):
        action = ctrl.step(parent, measured, drive, torch.zeros(2), torch.ones(2))
        assert action[:, :7].abs().max() <= 1
        for lane in range(2):
            if ctrl.moving[lane] and started_at[lane] is None:
                started_at[lane] = tick
                assert (drive[lane] - measured[lane]).abs().max() <= 0.025
        drive = drive + 0.05 * action[:, :7]
        samples.append(drive.clone())
        if ctrl.on.all():
            assert (action[:, -1] == 1).all()
    assert started_at[0] > started_at[1]
    for lane, tick in enumerate(started_at):
        path = torch.stack(samples[tick:])[:, lane]
        assert path.diff(dim=0).abs().max() < 0.02501
        progress = (path - measured[lane]) / (home[lane] - measured[lane])
        assert (progress.amax(dim=1) - progress.amin(dim=1)).abs().max() < 1e-5
    torch.testing.assert_close(drive, home, atol=1e-6, rtol=0)
    return {"command_only": True, "first_moving_ticks": started_at, "last_drive_abs_max_rad": float(drive.abs().max())}


def check_scoring():
    samples = 50
    pair = np.ones(samples, dtype=bool)
    hand = np.zeros(samples, dtype=bool)
    force = np.zeros(samples)
    bottom = np.full(samples, 0.10)
    q = np.zeros((samples, 7))
    v = np.zeros_like(q)
    stable = np.ones(samples, dtype=bool)
    def score():
        return score_episode(pair, hand, force, bottom, q, v, q[0], stable_grasp=stable)
    assert score()["uninterrupted_home"]
    stable[22] = False
    assert not score()["stayed_clear_home"]
    stable[22] = True
    np.testing.assert_allclose(cube_bottom_height(0.10, [1, 0, 0, 0], 0.02), 0.08)
    angled = [np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0]
    np.testing.assert_allclose(cube_bottom_height(0.10, angled, 0.02), 0.10 - np.sqrt(2) * 0.02)
    force[22] = 0.05
    assert score()["strict_end"] and not score()["uninterrupted_home"]
    force[22] = 0
    pair[22] = False
    assert score()["strict_end"] and not score()["uninterrupted_home"]
    pair[22] = True
    bottom[22] = 0.04
    assert score()["uninterrupted_home"] and not score()["stayed_clear_home"]
    v[-1, 0] = 0.20
    assert not score()["strict_end"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, help="Require this stable Pick parent to match")
    parser.add_argument("--gold", type=Path, help="Require this historical fixed-HOME checkpoint to match")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for name, supplied, default, sha in (("parent", args.parent, DEFAULT_PARENT, PARENT_SHA),
                                         ("gold", args.gold, DEFAULT_GOLD, GOLD_SHA)):
        f = supplied if supplied is not None else default
        if supplied is not None or f.is_file():
            verify_file(f, sha)
            report[name + "_sha"] = sha
        else:
            report[name + "_sha"] = "not checked (file absent); use --" + name
    report["original"] = replay_original()
    report["catchup"] = check_reference_tracking()
    check_scoring()
    report["scoring_boundary_checks"] = "passed"
    print(json.dumps(report, indent=2))

