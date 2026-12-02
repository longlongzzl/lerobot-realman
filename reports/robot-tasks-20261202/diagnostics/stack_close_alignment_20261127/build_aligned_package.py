"""Build the aligned capture experiment from the verified episode-HOME package."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
SCRATCH = ROOT.parents[1] / "tmp/stack_abs_retry_home_20261111"
TASK = "RM75StackCaptureAlignedEpisodeHome-v1"


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source anchor not unique: {old!r}")
    return text.replace(old, new)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    with tarfile.open(SCRATCH / "stack_episode_home_train_package.tar") as source:
        files = {member.name: source.extractfile(member).read()
                 for member in source if member.isfile()}
    manifest = json.loads(files.pop("SOURCE_MANIFEST.json"))
    assert manifest == {name: sha(data) for name, data in files.items()}
    for name in ("capture_credit.py", "actor_box_routes.py"):
        files[name] = (ROOT / name).read_bytes()
    reward = files["stack_grasp_reward.py"].decode()
    reward = edit(reward, "from lift_geometry import bottom_clearance",
                  "from lift_geometry import bottom_clearance\nfrom capture_credit import capture_alignment, capture_credit")
    reward = edit(reward, """        pad_center = .5 * (self.agent.finger1_pad.pose.p + self.agent.finger2_pad.pose.p)
        info["grasp_pad_distance"] = (self.cube_a.pose.p - pad_center).norm(dim=-1)""",
                  """        left_pad = self.agent.finger1_pad.pose.p
        right_pad = self.agent.finger2_pad.pose.p
        pad_center = .5 * (left_pad + right_pad)
        axis = right_pad - left_pad
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        info["grasp_pad_distance"] = (self.cube_a.pose.p - pad_center).norm(dim=-1)
        info["capture_alignment"] = capture_alignment(
            pad_center, axis, self.cube_a.pose.p, self.cube_half_sizes)""")
    reward = edit(reward, """        pair = pair_reward(
            self.agent.tcp.pose.p, cube.p, self._compute_stack_target_pos(),
            bottom_clearance(cube, self.cube_half_sizes), self._compute_gripper_open_reward(),""",
                  """        clearance = bottom_clearance(cube, self.cube_half_sizes)
        opening = self._compute_gripper_open_reward()
        pair = pair_reward(
            self.agent.tcp.pose.p, cube.p, self._compute_stack_target_pos(),
            clearance, opening,""")
    reward = edit(reward, '        placed = info["placed_after_release"] & info["cubeA_is_stable"]',
                  """        pair = pair + capture_credit(info["capture_alignment"], 1 - opening, clearance, info)
        placed = info["placed_after_release"] & info["cubeA_is_stable"]""")
    files["stack_grasp_reward.py"] = reward.encode()
    for name in ("runtime_install.py", "train_entry.py"):
        files[name] = files[name].replace(b"RM75StackTowerGraspEpisodeHome-v1", TASK.encode())
    train = files["train_entry.py"].decode()
    train = edit(train, "    m.Agent=stable_agent_class(m.Agent)",
                 """    from actor_box_routes import with_actor_boxes
    m.Agent=with_actor_boxes(stable_agent_class(m.Agent))""")
    train = edit(train, "    sampled=torch.zeros(4,device='cuda',dtype=torch.int64)",
                 """    sampled=torch.zeros(7,device='cuda',dtype=torch.int64)""")
    train = edit(train, """                sampled.add_(torch.stack([(gripper>0).sum(),(gripper<0).sum(),
                                          (gripper>=1).sum(),(gripper<=-1).sum()]))""",
                 """                final_info=result[-1]
                near=(final_info['capture_alignment']>.25) & ~final_info['touching_table']
                sampled.add_(torch.stack([(gripper>0).sum(),(gripper<0).sum(),
                                          (gripper>=1).sum(),(gripper<=-1).sum(),
                                          near.sum(),(near & (gripper>0)).sum(),
                                          final_info['grasp_bilateral_contact'].sum()]))""")
    train = edit(train, "        closing,opening,full_close,full_open=sampled.tolist()",
                 "        closing,opening,full_close,full_open,near,near_close,bilateral=sampled.tolist()")
    train = edit(train, "             opening_samples=opening,closing_samples=closing,full_open_samples=full_open,",
                 """             aligned_samples=near,aligned_and_closed_commands=near_close,bilateral_contacts=bilateral,
             opening_samples=opening,closing_samples=closing,full_open_samples=full_open,""")
    train = edit(train, "exp_name='stack_tower_grasp_fresh'", "exp_name='stack_capture_aligned_fresh'")
    files["train_entry.py"] = train.encode()
    native = files["native_entry.py"].decode()
    native = edit(native, "('grasp_bilateral_contact','grasp_pad_distance')",
                  "('grasp_bilateral_contact','grasp_pad_distance','capture_alignment')")
    native = edit(native, "        distances=info['grasp_pad_distance']",
                  """        strength=info['capture_alignment']
        assert bool(torch.isfinite(strength).all() & (strength>=0).all() & (strength<=1).all())
        distances=info['grasp_pad_distance']""")
    native = edit(native, "                                     normalized_reward_verified=True))",
                  "                                     peak_alignment=float(strength.max()),normalized_reward_verified=True))")
    files["native_entry.py"] = native.encode()

    reward_check = files["preflight_reference.py"].decode()
    reward_check = edit(reward_check, '    verify_policy()\n', """    verify_policy()
    from verify_capture import verify_capture, verify_box_route
    verify_capture()
    verify_box_route()
""")
    reward_check = edit(reward_check, "passed=True, reward_cases=8, synthetic_cpu_optimizer_steps=1,",
                        "passed=True, reward_cases=8, capture_credit=True, predicted_box_route=True, synthetic_cpu_optimizer_steps=1,")
    files["preflight_reference.py"] = reward_check.encode()
    files["verify_capture.py"] = (ROOT / "verify_capture.py").read_bytes()

    spec = json.loads(files["EXPERIMENT.json"])
    assert spec["parent_checkpoint"] is None and spec["initialization"] == "random_model_empty_adam"
    spec.update(task_version=TASK,
                reward_sha256=sha(files["stack_grasp_reward.py"]),
                capture_credit_sha256=sha(files["capture_credit.py"]),
                actor_box_routes_sha256=sha(files["actor_box_routes.py"]),
                experiment_design="Alignment-gated physical closing/holding and direct predicted RGB boxes, "
                                  "over the pinned Stack absolute gripper and episode HOME task.",
                authorization=dict(authorized=True, user_instruction="先把抓取改好，改完从头训，别续训",
                                   initial_training_cap=3000000,
                                   reason="Fresh matched 3M trial of the capture changes"))
    files["EXPERIMENT.json"] = json.dumps(spec, ensure_ascii=False, indent=2).encode()
    assert {name for name in files if name.endswith(".pt")} == {
        "inputs/placed_bank.pt", "inputs/train_bank.pt", "inputs/heldout_empty.pt"}
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    files["SOURCE_MANIFEST.json"] = json.dumps({name: sha(data) for name, data in files.items()},
                                               indent=2).encode()
    out = SCRATCH / "stack_capture_aligned_train_package.tar"
    with tarfile.open(out, "w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    (ROOT / "EXPERIMENT.json").write_bytes(files["EXPERIMENT.json"])
    print(json.dumps(dict(model_steps=spec["batch"]["planned_model_steps"], archive_sha256=sha(out.read_bytes()))))


if __name__ == "__main__":
    main()
