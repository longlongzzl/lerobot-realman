"""Build and check the per-episode HOME targets for frozen Stack reset rows."""
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PRIOR = ROOT.parent / "stack_abs_retry_home_20261111"
REST = np.array([np.pi/2, 0, 0, -np.pi/2, 0, -np.pi/2, np.pi/3], dtype=np.float32)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    bank = json.loads((PRIOR / "PLACED_BANK.json").read_text(encoding="utf-8"))
    evidence = {Path(path).name: (Path(path), digest) for path, digest in bank["evidence"].items()}
    for path, sha in evidence.values():
        assert sha256(path) == sha, path
    urdf = ElementTree.parse(evidence["3_RM75-B.urdf"][0])
    limits = np.array([[float(urdf.find(f"joint[@name='joint_{i}']/limit").attrib[key])
                        for key in ("lower", "upper")] for i in range(1, 8)], dtype=np.float32)
    rows = []
    starts = []
    homes = []
    speeds = []
    for seed in range(30001, 30009):
        with np.load(evidence[f"stack-s__final_ckpt__seed{seed}.npz"][0]) as trace:
            q = limits[:, 0] + trace["qnorm"][..., :7] * (limits[:, 1] - limits[:, 0])
            placed = trace["placed_after_release"] & trace["cubeA_is_stable"]
            assert not placed[0].any()
            for lane in range(q.shape[1]):
                eligible = placed[:, lane] & (np.linalg.norm(q[:, lane] - REST, axis=-1) > .35)
                if not eligible.any():
                    continue
                tick = int(np.flatnonzero(eligible)[0])
                # t=100 can draw joint readback from the next reset. A bank entry at
                # that tick would require independently synchronized source states.
                assert 0 < tick < 100, (seed, lane, tick)
                home = q[0, lane]
                rows.append(dict(seed=seed, lane=lane, t=tick, q_home=home.tolist()))
                starts.append(q[tick, lane])
                homes.append(home)
                speeds.append(float(np.abs(trace["qvel"][tick, lane, :7]).max()))
    assert len(rows) == bank["entries"]
    homes, starts, speeds = map(np.asarray, (homes, starts, speeds))
    old_distance = np.linalg.norm(starts - REST, axis=-1)
    offset = np.linalg.norm(homes - REST, axis=-1)
    goal_distance = np.linalg.norm(starts - homes, axis=-1)
    assert (goal_distance > .35).all() and offset.max() < .20
    previous = 7 + 3 * (1 - np.tanh(2 * old_distance)) + 1 - np.tanh(5 * speeds)
    simple = 8 - abs(starts - homes).mean(axis=-1)
    assert np.isfinite(simple).all()
    scale = np.linspace(1, 0, 9)[:, None, None]
    interpolated = homes + (starts - homes) * scale
    interpolation_score = -abs(interpolated - homes).mean(axis=-1)
    assert (np.diff(interpolation_score, axis=0) > 0).all()
    result = dict(
        scope="Offline reward comparison on the same archived released, stable Stack starts. "
              "Interpolation is a mathematical reward check.",
        released_starts=len(rows), placed_bank_sha256=bank["sha256"],
        source_joint_limit_sha256=evidence["3_RM75-B.urdf"][1],
        q_home_offset_median_l2_rad=float(np.median(offset)),
        q_home_offset_max_l2_rad=float(offset.max()),
        return_goal_initial_min_l2_rad=float(goal_distance.min()),
        return_goal_initial_median_l2_rad=float(np.median(goal_distance)),
        previous_reward_median_at_stable_start_ignoring_table=float(np.median(previous)),
        simple_reward_median_at_stable_start_ignoring_table=float(np.median(simple)),
        previous_position_gradient_median=float(np.median(6 / np.cosh(2 * old_distance)**2)),
        simple_reward_strictly_improves_on_joint_interpolation=len(rows),
        simulation_controls=0, ppo_updates=0,
    )
    (ROOT / "PLACED_HOME_TARGETS.json").write_text(json.dumps(dict(bank_sha256=bank["sha256"], rows=rows), indent=2))
    (ROOT / "HOME_TARGET_AUDIT.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
