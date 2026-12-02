"""Replay saved Pick HOME traces. Requires Python 3.9+ and NumPy; no simulator or GPU.

Typical use on the project machine:
    python -B audit_replay.py --project "D:/codex_project/机器人" --output evidence.json

For relocated copies, supply --traces and --urdf. Inputs are read-only. Output JSON
records input SHA-256 digests and one record per qualified takeover, in metres,
radians and 20 Hz control steps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


SEEDS = (942611, 942612)
FIELDS = [
    "q0:q6", "drive0:drive6", "arm_action0:arm_action6", "error", "max_speed",
    "cube_z", "stable", "true_clear", "triggered", "grip_command", "hand_table",
    "tcp_z", "cube_table_force", "grip_q",
]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def rotation(axis, angle):
    """Rodrigues rotations. The final two dimensions are 3 by 3."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.asarray(angle, dtype=np.float64)[..., None, None]
    return np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * (cross @ cross)


def tcp_chain(urdf):
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
    link = "gripper_tcp"
    chain = []
    while link in joints:
        j = joints[link]
        name = j.get("name")
        kind = j.get("type")
        origin = j.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        roll, pitch, yaw = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        fixed = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
        axis = None
        index = None
        if kind != "fixed":
            assert kind in ("revolute", "continuous") and name.startswith("joint_"), name
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            index = int(name.removeprefix("joint_")) - 1
        chain.append((name, xyz, fixed, axis, index))
        link = j.find("parent").get("link")
    chain.reverse()
    assert link == "base_link" and [j[4] for j in chain if j[4] is not None] == list(range(7))
    return chain


def wrist_height(q, chain):
    q = np.asarray(q, dtype=np.float64)
    shape = q.shape[:-1]
    angles = q.reshape(-1, 7)
    pos = np.zeros((len(angles), 3))
    rot = np.broadcast_to(np.eye(3), (len(angles), 3, 3))
    for _, xyz, fixed, axis, index in chain:
        pos += rot @ xyz
        rot = rot @ fixed
        if index is not None:
            rot = rot @ rotation(axis, angles[:, index])
    return pos[:, 2].reshape(shape)


def first_after(mask, step):
    found = np.flatnonzero(mask[step + 1:])
    return int(found[0] + 1) if len(found) else None


def audit_lane(v, qhome, t, seed, lane, final_held, final_home, chain):
    # t is the post-physics index of the 10th clear hold. The new command
    # first affects t+1. Offsets below are relative to the saved t frame.
    assert t + 10 < len(v)
    assert (v[t - 9:t + 1, 25] > 0.5).all() and t >= 9
    assert int((v[:, 26] > 0.5).argmax()) == t
    clear_mask = v[:, 25] > .5
    clear_ten = np.convolve(clear_mask.astype(int), np.ones(10, dtype=int), "full")[:len(v)] == 10
    settled = clear_ten & (v[:, 21] < .20) & (v[:, 22] < .20)
    assert final_held == bool(clear_ten[-1])
    assert final_home == bool(settled[-10:].all())
    assert np.allclose(v[:, 21], np.linalg.norm(v[:, :7] - qhome, axis=1), atol=2e-5, rtol=1e-5)

    q = v[t, :7].astype(np.float64)
    alpha = np.linspace(0., 1., 51)[:, None]
    sync = q + alpha * (qhome - q)

    # Change one coordinate at a time, using actual movement over the first
    # ten controls, to quantify local geometric sensitivity. These seven
    # finite changes are not additive in a nonlinear kinematic chain.
    isolated = np.tile(q, (7, 1))
    isolated[np.arange(7), np.arange(7)] = v[t + 10, :7]
    single_axis = wrist_height(isolated, chain) - wrist_height(q, chain)

    fourth_at_home = q.copy()
    fourth_at_home[3] = qhome[3]
    fourth_first = np.concatenate([q + alpha * (fourth_at_home - q),
                                   fourth_at_home + alpha * (qhome - fourth_at_home)])

    support = v[:, 30] >= .05
    hand_table = v[:, 28] > .5
    stable = v[:, 24] > .5
    clear = v[:, 25] > .5
    loss = first_after(~clear, t)
    cause = None
    wrist_delta = cube_delta = None
    if loss is not None:
        f = t + loss
        if stable[f] and not support[f]:
            cause = "below_physical_clearance"  # remaining predicate of true_clear
        elif stable[f] and support[f]:
            cause = "table_support_present"
        else:
            cause = "stable_grasp_predicate_failed"
        wrist_delta = float(v[f, 29] - v[t, 29])
        cube_delta = float(v[f, 23] - v[t, 23])

    return dict(seed=seed, lane_zero_based=lane, trigger_step_one_based=t + 1,
                physical_held_end=final_held, strict_home_end=final_home,
                first_ineligible_offset=loss, first_ineligible_cause=cause,
                wrist_delta_to_first_ineligible_m=wrist_delta, cube_center_delta_to_first_ineligible_m=cube_delta,
                first_support_offset=first_after(support, t), first_hand_table_offset=first_after(hand_table, t),
                first_lost_stability_offset=first_after(~stable, t), support_end=bool(support[-1]),
                stable_end=bool(stable[-1]), min_actual_wrist_m=float(v[t:, 29].min()),
                min_synchronized_fk_wrist_m=float(wrist_height(sync, chain).min()),
                min_joint4_first_fk_wrist_m=float(wrist_height(fourth_first, chain).min()),
                actual_wrist_delta_first10_m=float(v[t + 10, 29] - v[t, 29]),
                joint4_drive_minus_measured_entry_rad=float(v[t, 10] - v[t, 3]),
                joint4_drive_delta_first10_rad=float(v[t + 10, 10] - v[t, 10]),
                joint4_measured_delta_first10_rad=float(v[t + 10, 3] - v[t, 3]),
                isolated_axis_wrist_delta_first10_m=single_axis.tolist())


def dataset(trace_dir, seed, chain):
    json_path = trace_dir / f"ramp_closed_{seed}.json"
    npz_path = trace_dir / f"ramp_closed_{seed}.npz"
    d = json.loads(json_path.read_bytes())
    assert d["seed"] == seed and d["mode"] == "ramp_closed"
    with np.load(npz_path, allow_pickle=False) as trace:
        v = trace["values"]
        qhome = trace["q_home"].astype(np.float64)
        assert trace["fields"].tolist() == FIELDS
    assert v.shape == (320, d["n"], 32) and np.isfinite(v).all()
    assert np.allclose(qhome, np.asarray(d["q_home"]), atol=1e-7, rtol=0)
    rows = []
    residuals = []
    for i, step in enumerate(d["entry_step"]):
        if step == 0:
            continue
        assert [int(j) for j in np.flatnonzero(v[:, i, 26])[:1]] == [step - 1]
        residuals.append(float(np.max(np.abs(wrist_height(v[:, i, :7], chain) - v[:, i, 29]))))
        rows.append(audit_lane(v[:, i], qhome[i], step - 1, seed, i,
                               d["held_flags"][i], d["home_flags"][i], chain))
    assert len(rows) == d["trigger"]
    assert sum(r["strict_home_end"] for r in rows) == d["strict_physical_end"]
    assert max(residuals) < 1e-5, "FK height failed validation against recorded simulator TCP"
    meta = dict(seed=seed, natural_starts=d["n"], triggers=len(rows),
                npz_sha256=digest(npz_path), json_sha256=digest(json_path),
                max_fk_vs_recorded_tcp_z_m=max(residuals))
    return rows, meta


def span(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return dict(n=len(values), min=float(np.min(values)), median=float(np.median(values)),
                max=float(np.max(values))) if values else dict(n=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("D:/codex_project/机器人"))
    parser.add_argument("--traces", type=Path, help="directory containing both ramp_closed pairs")
    parser.add_argument("--urdf", type=Path, help="full path to the loaded RM75-B URDF")
    parser.add_argument("--output", type=Path, help="write JSON to this new or existing output file")
    args = parser.parse_args()
    traces = args.traces or args.project / "diagnostics/pick_home_joint_study_20261201/target_ramp"
    urdf = args.urdf or args.project / "diagnostics/full_task_closure_20261109/read_stack_kinematics_1550_remote_sources/3_RM75-B.urdf"
    chain = tcp_chain(urdf)
    rows, metadata = [], []
    for seed in SEEDS:
        part, meta = dataset(traces, seed, chain)
        rows.extend(part)
        metadata.append(meta)

    lost = [r for r in rows if not r["physical_held_end"]]
    summary = dict(natural_starts=sum(m["natural_starts"] for m in metadata), triggers=len(rows),
                   held_end=len(rows)-len(lost), strict_end=sum(r["strict_home_end"] for r in rows),
                   supported_again=sum(r["first_support_offset"] is not None for r in rows),
                   strict_end_without_any_resupport=sum(r["strict_home_end"] and r["first_support_offset"] is None for r in rows),
                   first_support_offset_steps=span(rows, "first_support_offset"),
                   terminally_ineligible=len(lost),
                   lost_first_below_clearance=sum(r["first_ineligible_cause"]=="below_physical_clearance" for r in lost),
                   lost_first_stability=sum(r["first_ineligible_cause"]=="stable_grasp_predicate_failed" for r in lost),
                   lost_first_ineligible_offset_steps=span(lost,"first_ineligible_offset"),
                   lost_wrist_delta_to_first_ineligible_m=span(lost,"wrist_delta_to_first_ineligible_m"),
                   lost_cube_center_delta_to_first_ineligible_m=span(lost,"cube_center_delta_to_first_ineligible_m"),
                   lost_with_hand_table=sum(r["first_hand_table_offset"] is not None for r in lost),
                   lost_ending_supported_without_stability=sum(r["support_end"] and not r["stable_end"] for r in lost),
                   min_actual_wrist_m=span(rows, "min_actual_wrist_m"),
                   min_synchronized_fk_wrist_m=span(rows, "min_synchronized_fk_wrist_m"),
                   min_joint4_first_fk_wrist_m=span(rows, "min_joint4_first_fk_wrist_m"),
                   joint4_drive_minus_measured_entry_rad=span(rows, "joint4_drive_minus_measured_entry_rad"),
                   joint4_drive_delta_first10_rad=span(rows, "joint4_drive_delta_first10_rad"),
                   joint4_measured_delta_first10_rad=span(rows, "joint4_measured_delta_first10_rad"),
                   actual_wrist_delta_first10_m=span(rows,"actual_wrist_delta_first10_m"),
                   median_isolated_axis_wrist_delta_first10_m=np.median(
                       [r["isolated_axis_wrist_delta_first10_m"] for r in rows],axis=0).tolist())
    result = dict(protocol=dict(source_mode="ramp_closed", seeds=list(SEEDS), control_hz=20,
                         support_force_N=.05, bottom_clearance_m=.04, min_static_path_samples_per_segment=51,
                         fk_world_z="base_link aligned z, no fitted transform; validated vs native TCP on all 320 frames of each triggered lane",
                         static_path_scope="initial measured q to that lane's measured reset q_home; only TCP z, not carried-object dynamics or collision clearance",
                         timing="offset 1 = first physical frame after takeover command; summaries include only natural starts with a qualifying pick",
                         first_loss_scope="stable records a combined bilateral-hold/no-hand-table condition; separate per-finger forces and the exact cube quaternion are absent from these archives"),
                  input=dict(urdf_name=urdf.name, urdf_sha256=digest(urdf), source_files=metadata),
                  summary=summary, lanes=rows)
    text = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if args.output:
        assert args.output.resolve() not in {
            urdf.resolve(), *(f.resolve() for f in traces.glob("ramp_closed_*"))}, "Output must differ from source"
        args.output.write_text(text, encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

