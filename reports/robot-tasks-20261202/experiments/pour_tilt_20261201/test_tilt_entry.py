"""Exercise the task's actual evaluate/get_info/reward methods with controlled CPU tensors."""
import ast
import json
import math
from types import SimpleNamespace

import torch
from audit_reward import ARCHIVE, HERE, TASK, rotation


def task_instance(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "RM75PourWaterRGBEnv")
    # Only the simulator base class and Gym registration are omitted.
    cls.bases, cls.decorator_list = [], []
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and f.name in ("credit_update", "potential", "pour_tilt_progress")] + [cls]
    ns = dict(torch=torch, math=math, GAMMA=.99, quaternion_to_matrix=rotation)
    exec(compile(tree, str(path), "exec"), ns)
    t = ns[cls.name].__new__(ns[cls.name])
    t.support_z = .10
    def pose(p):
        q = torch.tensor([[1., 0., 0., 0.]])
        return SimpleNamespace(p=p, q=q, raw_pose=torch.cat((p, q), dim=-1))
    t.holder = SimpleNamespace(pose=pose(torch.tensor([[.3, 0., .1]])), linear_velocity=torch.zeros(1, 3))
    t.bottle = SimpleNamespace(pose=pose(torch.zeros(1, 3)))
    t.agent = SimpleNamespace(finger1_link="left", finger2_link="right", tcp_pose=pose(torch.zeros(1, 3)),
                              finger1_pad=SimpleNamespace(pose=pose(torch.zeros(1, 3))),
                              finger2_pad=SimpleNamespace(pose=pose(torch.zeros(1, 3))))
    t.scene = SimpleNamespace(get_pairwise_contact_forces=lambda link, actor:
                              torch.tensor([[0., 1. if link == "left" else -1., 0.]]))
    t._joint_margin = lambda: torch.ones(1, 7)
    t._holder_initial = t.holder.pose.p.clone()
    t._elapsed_steps = torch.zeros(1, dtype=torch.long)
    t._last_update = torch.full_like(t._elapsed_steps, -1)
    for key in ("_hold","_down_count","_grasp_dwell"):
        setattr(t,key,torch.zeros(1, dtype=torch.long))
    for key in ("_lifted_once","_grasped_once","_phi_init"):
        setattr(t,key,torch.zeros(1, dtype=torch.bool))
    for key in ("_credited","_spill_credited"):
        setattr(t,key,torch.zeros(1,16,dtype=torch.bool))
    for key in ("_shaping","_capture_bonus","_spill_new","_phi_prev"):
        setattr(t,key,torch.zeros(1))
    flags = torch.zeros(1,16,dtype=torch.bool)
    xyz = torch.zeros(1,16,3)
    t._water_state = lambda: (xyz, xyz, flags, flags, flags, rotation(t.holder.pose.q), rotation(t.bottle.pose.q))
    return t


def sample(t, angle, dx=0., bottom_z=.28):
    rad = math.radians(angle)
    p = t.bottle.pose
    p.q = torch.tensor([[math.cos(rad/2), 0., math.sin(rad/2), 0.]])
    axis = rotation(p.q)[...,2]
    p.p = torch.tensor([[.3 + dx - .145*math.sin(rad), 0., bottom_z]])
    p.raw_pose = torch.cat((p.p, p.q), dim=-1)
    grasp = p.p + .09*axis
    t.agent.finger1_pad.pose.p = grasp-torch.tensor([[0.,.03,0.]])
    t.agent.finger2_pad.pose.p = grasp+torch.tensor([[0.,.03,0.]])
    info = t.get_info()
    reward = t.compute_normalized_dense_reward(None, torch.zeros(1,8), info)
    assert torch.equal(t.get_info()["shaping"], info["shaping"])
    assert not info["success"].item() and not info["fail"].item()
    t._elapsed_steps += 1
    return info["tilt_progress"].item(), reward.item()


def run():
    result = {}
    for name, path in (("original",ARCHIVE/"round22/evidence"/TASK),("candidate",HERE/TASK)):
        env = task_instance(path)
        for _ in range(5):
            sample(env, 0)
        progress, reward = sample(env, 10)
        _, hold = sample(env, 10)
        far, _ = sample(env, 10, dx=.07)
        low, _ = sample(env, 10, bottom_z=.20)
        assert hold == 0.
        result[name] = dict(aligned_ten_degree_progress=progress, moving_normalized_reward=reward,
                            static_reward=hold, lateral_70mm_progress=far, below_rim_progress=low)
    assert result["original"]["aligned_ten_degree_progress"] == 0
    assert math.isclose(result["candidate"]["aligned_ten_degree_progress"],10/150,abs_tol=1e-6)
    assert result["candidate"]["moving_normalized_reward"] > result["original"]["moving_normalized_reward"]
    assert result["candidate"]["lateral_70mm_progress"] == result["candidate"]["below_rim_progress"] == 0
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

