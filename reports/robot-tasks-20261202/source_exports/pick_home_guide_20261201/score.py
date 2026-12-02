"""Per-episode scoring, after physics and before auto-reset, from time-ordered arrays."""
import numpy as np


def cube_bottom_height(center_z, quat_wxyz, half_size):
    """Lowest world-z of a rotated cube, for one or more frames."""
    quat = np.asarray(quat_wxyz, dtype=float)
    if quat.shape[-1] != 4 or not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=2e-4):
        raise ValueError("Expected normalized w,x,y,z quaternions")
    w, x, y, z = np.moveaxis(quat, -1, 0)
    vertical_extent = np.abs(2 * (x * z - w * y)) + np.abs(2 * (y * z + w * x)) + np.abs(1 - 2 * (x*x + y*y))
    return np.asarray(center_z) - np.asarray(half_size) * vertical_extent


def score_episode(bilateral, hand_table, cube_table_force, cube_bottom_z, arm_q, arm_qvel,
                  home, *, stable_grasp):
    """Pass the native per-frame home_stable_grasp in addition to raw bilateral contact."""
    pair = np.asarray(bilateral, dtype=bool)
    hand = np.asarray(hand_table, dtype=bool)
    stable = np.asarray(stable_grasp, dtype=bool)
    force = np.asarray(cube_table_force)
    bottom = np.asarray(cube_bottom_z)
    q, qvel, goal = map(np.asarray, (arm_q, arm_qvel, home))
    if (pair.ndim != 1 or not len(pair) or hand.shape != pair.shape or force.shape != pair.shape
            or stable.shape != pair.shape or bottom.shape != pair.shape or q.shape != (len(pair), 7) or qvel.shape != q.shape
            or goal.shape != (7,)):
        raise ValueError("Expected one episode, T samples and seven joints")
    if not all(np.isfinite(a).all() for a in (force, bottom, q, qvel, goal)):
        raise ValueError("Non-finite episode measurement")
    clear = stable & pair & ~hand & (force < 0.05) & (bottom > 0.04)
    near = np.linalg.norm(q - goal, axis=1) < 0.20
    slow = np.abs(qvel).max(axis=1) < 0.20
    clear_run = home_run = 0
    lift = None
    for frame, (free, near_goal, stopped) in enumerate(zip(clear, near, slow)):
        clear_run = clear_run + 1 if free else 0
        if clear_run >= 10 and lift is None:
            lift = frame
        home_run = home_run + 1 if clear_run >= 10 and near_goal and stopped else 0
    strict_end = home_run >= 10
    if lift is None:
        return dict(lift_frame=None, re_supported=False, lost_bilateral=False, hand_hit=False,
                    near_end=bool(near[-1]), held_end=False, strict_end=False,
                    uninterrupted_home=False, stayed_clear_home=False)
    carry = slice(lift, None)
    support = bool((force[carry] >= 0.05).any())
    lost = bool((~pair[carry]).any())
    hit = bool(hand[carry].any())
    return dict(lift_frame=lift, re_supported=support, lost_bilateral=lost, hand_hit=hit,
                near_end=bool(near[-1]), held_end=clear_run >= 10, strict_end=strict_end,
                uninterrupted_home=strict_end and not support and not lost,
                stayed_clear_home=strict_end and bool(clear[carry].all()))

