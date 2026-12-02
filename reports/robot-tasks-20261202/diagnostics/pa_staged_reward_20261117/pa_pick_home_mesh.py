"""Pick physical carry reward adapted to the PA collision geometry."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from pick_home_budget import holding_adjustment
from pick_dense_episode import dense_held_home
from pick_home_counter import CarryHomeTracker


@lru_cache(maxsize=512)
def vertices(filename):
    with Path(filename).open() as stream:
        points = [line.split()[1:4] for line in stream if line.startswith("v ")]
    points = np.asarray(points, dtype=np.float32)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"Invalid collision vertices in {filename}")
    return points


def mesh_bottom(env):
    # Shapes and scales are fixed between scene reconfigurations.
    if getattr(env, "_bottom_actor", None) is not env.cube:
        from pick_anything import parent
        arrays = [vertices(str(parent.VISDEX_URDF_ROOT / str(model) / "collision_model_vhacd.obj"))
                  for model in env.visdex_model_ids]
        packed = np.stack([np.pad(a, ((0, max(map(len, arrays)) - len(a)), (0, 0)), mode="edge")
                           for a in arrays])
        env._bottom_points = torch.as_tensor(packed, device=env.device) * env.visdex_scales[:, None, None]
        env._bottom_actor = env.cube
    pose = env.cube.pose
    w, x, y, z = pose.q.unbind(-1)
    axis = torch.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], dim=-1)
    local_min = torch.bmm(env._bottom_points, axis.unsqueeze(-1)).squeeze(-1).amin(-1)
    return pose.p[:, 2] + local_min - env.dr_table_height


def install(task):
    base_evaluate = task.evaluate
    base_reward = task.compute_dense_reward
    base_reset = task._initialize_episode
    base_extra = task._get_obs_extra

    def reset(env, indices, options):
        base_reset(env, indices, options)
        if not hasattr(env, "_pick_tracker"):
            env._pick_tracker = CarryHomeTracker(env.num_envs, env.device)
            env._pick_qhome = env.initial_arm_qpos.clone()
            env._pick_pending = torch.ones_like(env._elapsed_steps, dtype=torch.bool)
        env._pick_pending[indices] = True
        env._pick_tracker.reset(indices)

    def evaluate(env):
        info = base_evaluate(env)
        q = env.agent.robot.get_qpos()[:, :7]
        env._pick_qhome.copy_(torch.where(env._pick_pending[:, None], q, env._pick_qhome))
        env._pick_pending.zero_()
        d = (q - env._pick_qhome).norm(dim=-1)
        info.update(home_error_l2=d, home_stable_grasp=(info["grasp_bilateral_contact"] &
                    (info["grasp_hold_steps"] >= 3) & ~info["touching_table"]))
        delta, bottom, air, credit = holding_adjustment(env, info, info["home_height"], .5)
        speed = env.agent.robot.get_qvel()[:, :7].abs().amax(-1)
        settled = air & (bottom > .04) & (env._events.lift_steps >= 10) & (d < .20) & (speed < .20)
        current, ever, event = env._pick_tracker.update(env._elapsed_steps, settled)
        home = dense_held_home(air, bottom, d) + torch.where(air, 6*credit, 0.) + current.float() + 8*event.float()
        info.update(pick_home_raw=home, pick_delta_raw=delta, pick_air=air, pick_bottom=bottom,
                    pick_home_current=current, pick_home_ever=ever, success=current)
        return info

    def extra(env, info):
        obs = base_extra(env, info)
        obs["dist_to_rest_qpos"] = env._get_arm_target_qpos() - env._pick_qhome
        return obs

    def reward(env, obs, action, info):
        return base_reward(env, obs, action, info) + info["pick_home_raw"] + info["pick_delta_raw"]

    task._initialize_episode = reset
    task.evaluate = evaluate
    task._get_obs_extra = extra
    task.compute_dense_reward = reward
    return reward

