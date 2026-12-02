"""Rescore the archived actions. Uses the actual task's Torch tilt and potential functions."""
import ast
import gzip
import hashlib
import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "claude_runs_20261023" / "pour"
TASK = "RM75_pour_water_rgb_v1.py"
MODES = ("full", "miss", "touch", "lift", "nogrip")
SEEDS = range(251101, 251109)


def reward_namespace(path):
    # Load only pure Torch functions. Running the Gym registration requires the Linux training stack.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and f.name in ("potential", "pour_tilt_progress")]
    ns = {"torch": torch, "math": math}
    exec(compile(tree, str(path), "exec"), ns)
    return ns


def rotation(q):
    # SAPIEN stores (w,x,y,z). Return rotation matrix, local axes in columns.
    w, x, y, z = q.unbind(-1)
    s = 2 / q.square().sum(-1)
    return torch.stack((1-s*(y*y+z*z), s*(x*y-w*z), s*(x*z+w*y),
                        s*(x*y+w*z), 1-s*(x*x+z*z), s*(y*z-w*x),
                        s*(x*z-w*y), s*(y*z+w*x), 1-s*(x*x+y*y)), -1).unflatten(-1, (3, 3))


def audit_batch(path, new, old, mode):
    raw = path.read_bytes()
    frames = json.loads(gzip.decompress(raw))
    assert [r["t"] for r in frames] == list(range(len(frames)))
    def field(key):
        return torch.tensor([r[key] for r in frames])
    b, h = field("bottle"), field("holder")
    br, hr = rotation(b[..., 3:]), rotation(h[..., 3:])
    axis, up = br[..., 2], hr[..., 2]
    cosine = field("tilt")
    assert torch.allclose(axis[..., 2], cosine, atol=2e-5)
    mouth = b[..., :3] + .145 * axis
    rim = h[..., :3] + .119015 * up
    projection = (br * up.unsqueeze(-1)).sum(-2)
    drop = (.145 * projection[..., 2].clamp(min=0) + .0275 * projection[..., 0].abs()
            + .025 * projection[..., 1].abs())
    goal = h[..., :3] + up * (.119015 + .04 + drop).clamp(min=.19).unsqueeze(-1)
    move = 1 - torch.tanh(6 * (mouth-goal).norm(dim=-1))
    held = field("stable")
    clearance = field("clearance")
    old_tilt = ((.8 - cosine) / 1.6).clamp(0, 1)
    new_tilt = new["pour_tilt_progress"](axis, mouth-rim, .10+clearance-rim[..., 2], .032)
    lift = ((clearance - .003) / .08).clamp(0, 1)
    zeros = torch.zeros_like(move)
    def contribution(ns, tilt):
        return ns["potential"](zeros, zeros, held.float(), lift, move, tilt)
    delta = contribution(new, new_tilt) - contribution(old, old_tilt)
    assert not held[0].any()  # pre-step potential difference is zero at these near starts
    increment = torch.diff(delta, dim=0, prepend=zeros[:1])
    reward, live, success = field("reward"), field("live"), field("success")
    failure = (reward + 1.4).abs() < 1e-5  # native fixed fail reward / 4
    assert torch.allclose(reward[success], torch.full_like(reward[success], 5.))
    assert torch.equal(live[:-1] & ~live[1:], (success | failure)[:-1] & live[:-1])
    adjusted = reward + torch.where(success | failure, zeros, increment / 4)
    # Use the historically calibrated contact penalty for BOTH returns in the pair audit.
    cost = (field("touch") + .1*field("push")) / 4
    disc = .99 ** torch.arange(len(frames), dtype=torch.float64).unsqueeze(-1)
    returns = [((r-cost)*live*disc).sum(0) for r in (reward, adjusted)]
    contact = (live & ((field("bforce") > .2) | (field("rforce") > .2) | (field("shift") > .005))).any(0)
    lifted = (live & held & (clearance >= .05)).any(0)
    tipped = (live & held & (cosine <= -.5)).any(0)
    captured = (live & (field("capture") > 0)).any(0)
    won = (live & success).any(0)
    last = live.sum(0)-1
    ix = torch.arange(len(last))
    valid = {"full": won & ~contact, "miss": lifted & tipped & ~captured & ~won & ~contact,
             "touch": contact, "lift": held[last, ix] & (clearance[last, ix]>=.05) & ~tipped & ~captured & ~won & ~contact,
             "nogrip": ~(live & held).any(0) & ~lifted & ~captured & ~won}[mode]
    # Count direct angular credit on logged consecutive steps at fixed geometry of the later frame.
    # This separates a wrist motion from changes in position, grip and clearance.
    angle = torch.atan2(axis[..., :2].norm(dim=-1), axis[..., 2])
    prev = angle[:-1]
    now = angle[1:]
    aligned = new_tilt[1:] > 0
    early = (live[1:] & held[1:] & held[:-1] & aligned & (now <= math.acos(.8))
             & (now-prev > math.radians(.25)) & ~(failure | success)[1:])
    assert not old_tilt[1:][early].any()
    assert not (new_tilt[(.10 + clearance <= rim[..., 2]) | ((mouth-rim)[..., :2].norm(dim=-1) >= .064)]>0).any()
    return {"valid":valid, "returns":returns, "early_scenes":int(early.any(0).sum()),
            "early_steps":int(early.sum()), "sha256":hashlib.sha256(raw).hexdigest()}


def run():
    torch.set_num_threads(1)
    path = HERE / TASK
    new = reward_namespace(path)
    old = reward_namespace(ARCHIVE / "round22/evidence" / TASK)
    angles = torch.deg2rad(torch.tensor([0., 5., 10., 20., 36., 90., 150.]))
    axis = torch.stack((angles.sin(), angles*0, angles.cos()), dim=-1)
    values = new["pour_tilt_progress"](axis, torch.zeros_like(axis), angles*0+.04, .032)
    assert torch.allclose(values, angles / math.radians(150), atol=1e-6)
    d = {}
    for seed in SEEDS:
        d[seed] = {}
        for mode in MODES:
            p = ARCHIVE / "round24/traces" / f"trace24_{mode}_{seed}.json.gz"
            d[seed][mode] = audit_batch(p, new, old, mode)
    pairs = {}
    for a,b in (("full","miss"),("full","touch"),("full","lift"),("lift","touch"),("lift","nogrip")):
        n, old_wins, new_wins = 0, 0, 0
        for batch in d.values():
            left, right = batch[a], batch[b]
            valid = left["valid"] & right["valid"]
            n += int(valid.sum())
            old_wins += int(((left["returns"][0]>right["returns"][0]) & valid).sum())
            new_wins += int(((left["returns"][1]>right["returns"][1]) & valid).sum())
        pairs[a+">"+b] = {"pairs":n, "old_wins":old_wins, "candidate_wins":new_wins}
    calibration = json.loads((ARCHIVE / "round24/pair_calibration24.json").read_text())
    for ref in calibration["calibrated"]:
        pair = pairs[ref["pair"]]
        assert (pair["pairs"], pair["old_wins"]) == (ref["n"], ref["wins"]), (pair, ref["pair"])
    return {"task_sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "seeds":list(SEEDS),
            "initial_scenes":256, "fixed_action_trajectories":1280, "pairs":pairs,
            "full_early_tilt_episodes":sum(b["full"]["early_scenes"] for b in d.values()),
            "full_early_tilt_steps":sum(b["full"]["early_steps"] for b in d.values()),
            "aligned_tilt_angles_deg":angles.rad2deg().round().int().tolist(), "candidate_progress":values.tolist(),
            "scope":"Offline reward comparison on archived script actions. Same trajectories and physical outcomes for both columns.",
            "trace_sha256":{str(seed):{m:v["sha256"] for m,v in b.items()} for seed,b in d.items()}}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

