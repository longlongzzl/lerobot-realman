"""Show the ordinary Gym reset on the original RM75 simulation runtime.

Usage: python check_reset.py --manifest /path/to/P3_dist/run_manifest.json
The manifest supplies camera/asset paths for that host. No policy action is taken.
"""
import argparse
import ast
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=251101)
    parser.add_argument("--num-envs", type=int, default=8)
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--practice", action="store_true")
    entry.add_argument("--far", action="store_true")
    args = parser.parse_args()
    import gymnasium as gym
    import torch
    import RM75_pour_water_desk as task

    manifest = json.loads(args.manifest.read_text())
    config = manifest["args"]
    kwargs = ast.literal_eval(config["env_kwargs"])
    env_id = task.PRACTICE_ID if args.practice else task.ENV_ID if args.far else task.HOME_ID
    env = gym.make(env_id, num_envs=args.num_envs,
                   obs_mode="rgb+segmentation", control_mode=config["control_mode"],
                   sim_backend="physx_cuda", reconfiguration_freq=0, **kwargs)
    try:
        _, info = env.reset(seed=args.seed, options={"reconfigure":True})
        u = env.unwrapped
        expected = torch.tensor(u.start_arm_qpos, device=u.device).expand_as(u.agent.robot.qpos[:,:7])
        assert torch.allclose(u.agent.robot.qpos[:,:7], expected, atol=1e-4, rtol=0)
        gap = info["grasp_center_dist"]
        assert not bool(info["is_grasped"].any())
        if args.practice:
            assert .08 < float(gap.min()) <= float(gap.max()) < .13
        elif args.far:
            assert float(gap.min()) > .24
        else:
            import full_table_layout as table
            poses = (u.bottle.pose, u.holder.pose)
            centers = [table.rotate(obj.p[:,:2] - obj.p.new_tensor(task.DESK_CENTER),
                                    obj.p.new_tensor(-task.DESK_YAW)) for obj in poses]
            angle = 2*torch.atan2(poses[0].q[:,3], poses[0].q[:,0])-task.DESK_YAW
            eb, eh, sep = table.placement_clearances(*centers, angle)
            assert torch.all((eb >= table.EDGE_MARGIN-1e-5) & (eh >= table.EDGE_MARGIN-1e-5))
            assert torch.all(sep >= table.MIN_GAP-1e-5)
        print(json.dumps(dict(env=env_id, seed=args.seed, hand_to_grasp_m=gap.tolist(),
                              arm_qpos_rad=u.agent.robot.qpos[0,:7].tolist())))
    finally:
        env.close()


if __name__ == "__main__":
    main()

