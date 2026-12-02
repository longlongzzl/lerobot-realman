"""Install the H-alpha ablation on an exact private copy of the archived Pick k=1 task."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

PINS = {
    "task.py": "a0d9554dcc901f1e77eab49293dcf35714dfdb744b251d63a34b30bc6ee7ac29",
    "reflong_grasp_reward.py": "a35a695b60e2de1b48c7c77531bc0d9705f0d5e6e238f83b5e9401017c07742f",
    "dense_episode_home.py": "b792c570755bc89688896721a48465e56ac93748c0641162c3e31fd52c3fd4d6",
}
BASE_IMPORT = "from dense_episode_home import dense_held_home\n"
NEW_IMPORT = BASE_IMPORT + "from home_budget_reward import holding_adjustment\n"
OLD_RETURN = "            return grasp_reward(info, distance, height) + info['home_reward']"
HELPER_NAME = "home_budget_reward.py"
HELPER = '''"""Reallocate the post-grasp lift budget using physical clearance and measured joint error."""
import torch


def holding_adjustment(env, info, nominal_height, alpha):
    pose = env.cube_a.pose
    w, x, y, z = pose.q.unbind(-1)  # SAPIEN stores unit quaternions in wxyz order.
    world_z = torch.stack((
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), dim=-1)
    bottom = pose.p[:, 2] - env.cube_half_sizes * world_z.abs().sum(dim=-1)
    if alpha == 0.0:
        return torch.zeros_like(nominal_height), bottom

    force = env.scene.get_pairwise_contact_forces(env.cube_a, env.table_scene.table)
    unsupported = force.norm(dim=-1) < 0.05
    stable = info["home_stable_grasp"]  # Current bilateral, hold_steps >= 3, hand clear of table.
    distance = info["home_error_l2"]
    current_air = stable & unsupported & torch.isfinite(bottom) & torch.isfinite(distance)
    proximity = ((3.0 - distance) / (3.0 - 0.20)).clamp(0, 1)
    clearance = (bottom / 0.04).clamp(0, 1)
    air_credit = torch.where(current_air, clearance * proximity, 0.0)

    nominal_lift = (nominal_height / 0.04).clamp(0, 1)
    nominal_credit = torch.where(info["grasp_bilateral_contact"], nominal_lift, 0.0)
    delta = (3.0 * alpha) * (air_credit - nominal_credit)
    return torch.where(info["grasp_ever"], delta, 0.0), bottom
'''


def replacement(alpha):
    return "\n".join((
        "            raw = grasp_reward(info, distance, height) + info['home_reward']",
        f"            delta, bottom = holding_adjustment(self, info, height, alpha={alpha!r})",
        "            info['holding_delta_raw'] = delta",
        "            info['physical_cube_bottom'] = bottom",
        "            return raw + delta",
    ))


def digest(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def atomic_write(path, source):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".",
                            encoding="utf-8", newline="\n", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(source)
        except BaseException:
            stream.close()
            tmp.unlink()
            raise
    try:
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def install_reward(root, alpha=0.5):
    """Install on a k=1 copy. Alpha is fixed in task.py and identical retries are idempotent."""
    root = Path(root)
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    task = root / "task.py"
    helper = root / HELPER_NAME
    for name in ("reflong_grasp_reward.py", "dense_episode_home.py"):
        if digest((root / name).read_text(encoding="utf-8")) != PINS[name]:
            raise ValueError("k=1 reference mismatch: " + name)
    original = task.read_text(encoding="utf-8")
    if helper.exists() and helper.read_text(encoding="utf-8") != HELPER:
        raise ValueError("conflicting " + HELPER_NAME)
    if NEW_IMPORT in original:
        restored = original.replace(NEW_IMPORT, BASE_IMPORT).replace(replacement(alpha), OLD_RETURN)
        if digest(restored) != PINS["task.py"] or not helper.is_file():
            raise ValueError("installed task does not match this alpha and helper")
        return [task, helper]
    if digest(original) != PINS["task.py"]:
        raise ValueError("k=1 reference mismatch: task.py")
    if original.count(BASE_IMPORT) != 1 or original.count(OLD_RETURN) != 1:
        raise ValueError("k=1 reward location does not match")
    updated = original.replace(BASE_IMPORT, NEW_IMPORT).replace(OLD_RETURN, replacement(alpha))
    ast.parse(HELPER)
    ast.parse(updated)
    if not helper.exists():
        atomic_write(helper, HELPER)
    atomic_write(task, updated)
    return [task, helper]


def self_test(reference):
    """Run only the archived and installed reward methods with CPU tensors, without ManiSkill."""
    import torch
    from types import SimpleNamespace

    reference = Path(reference)
    if reference.is_file():
        sources = json.loads(reference.read_text(encoding="utf-8-sig"))["data"]["files"]
    else:
        sources = {n: (reference / n).read_text(encoding="utf-8") for n in PINS}
    for name in PINS:
        if digest(sources[name]) != PINS[name]:
            raise ValueError("self-test requires the original k=1 source: " + name)

    class ContactScene:
        def __init__(self, cube, table, forces):
            self.cube, self.table, self.forces = cube, table, forces
            self.calls = 0

        def get_pairwise_contact_forces(self, cube, table):
            assert cube is self.cube and table is self.table
            self.calls += 1
            return self.forces

    count = 12
    z = torch.full((count,), 0.065)
    z[4], z[10] = 0.040, 0.022
    pose = SimpleNamespace(p=torch.zeros((count, 3)), q=torch.zeros((count, 4)))
    pose.p[:, 2] = z
    pose.q[:, 0] = 1
    pose.q[4] = torch.tensor([math.cos(math.pi / 8), math.sin(math.pi / 8), 0, 0])
    half = torch.full((count,), 0.02)
    pair = torch.ones(count, dtype=torch.bool)
    pair[7] = False
    post = torch.ones_like(pair)
    post[0] = False
    steps = torch.full((count,), 12)
    steps[0], steps[5] = 2, 2
    touching = torch.zeros_like(pair)
    touching[6] = True
    force = torch.zeros((count, 3))
    force[2, 1] = 0.05
    force[3, 1] = torch.nextafter(torch.tensor(0.05), torch.tensor(0.0))
    force[9, :2] = 0.04
    d = torch.tensor([2.68, 2.68, .20, .20, .20, .20, .20, .20, 3.5, .20, .20, 1.6])
    stable = pair & (steps >= 3) & ~touching
    cube = SimpleNamespace(pose=pose)
    table = object()
    scene = ContactScene(cube, table, force)
    self = SimpleNamespace(scene=scene, cube_a=cube, cube_half_sizes=half,
                           table_scene=SimpleNamespace(table=table),
                           agent=SimpleNamespace(tcp=SimpleNamespace(pose=SimpleNamespace(p=pose.p + .01))))
    scope = {"torch": torch, "REWARD": "reflong_full_hold"}
    exec(sources["reflong_grasp_reward.py"], scope)
    exec(sources["dense_episode_home.py"], scope)
    home = scope["dense_held_home"](stable, z-half, d)
    home[3] += 9  # Existing current +1 and first-home +8 flow through unchanged.
    data = dict(grasp_bilateral_contact=pair, grasp_ever=post, grasp_hold_steps=steps,
                home_stable_grasp=stable, touching_table=touching, home_error_l2=d,
                home_reward=home, grasp_event=torch.arange(count) % 3 == 0,
                lift_event=torch.arange(count) % 4 == 0)

    def run_methods(source, scope):
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "PickCubeFleet8")
        methods = [n for n in cls.body if getattr(n, "name", None) in
                   ("compute_dense_reward", "compute_normalized_dense_reward")]
        exec(compile(ast.Module(body=methods, type_ignores=[]), "task.py", "exec"), scope)
        self.compute_dense_reward = lambda obs, act, info: scope["compute_dense_reward"](self, obs, act, info)
        info = dict(data)
        result = scope["compute_normalized_dense_reward"](self, None, None, info)
        return result, info

    original, _ = run_methods(sources["task.py"], scope)
    expected_bottom = z - half
    expected_bottom[4] = 0.04 - math.sqrt(2) * 0.02
    expected = torch.tensor([
        0, 1.5*((3-2.68)/2.8-1), -1.5, 0,
        1.5*((0.04-math.sqrt(2)*0.02)/0.04-0.5),
        -1.5, -1.5, 0, -1.5, -1.5, 0, -0.75,
    ])
    for alpha in (0.0, 0.5):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
            root = Path(scratch)
            for name in PINS:
                (root / name).write_text(sources[name], encoding="utf-8")
            task, helper = install_reward(root, alpha)
            assert install_reward(root, alpha) == [task, helper]
            assert {p.name for p in root.iterdir()} == set(PINS) | {HELPER_NAME}
            assert all((root / n).read_text(encoding="utf-8") == sources[n]
                       for n in ("dense_episode_home.py", "reflong_grasp_reward.py"))
            exec(helper.read_text(encoding="utf-8"), scope)
            prior_calls = scene.calls
            result, info = run_methods(task.read_text(encoding="utf-8"), scope)
            delta = expected if alpha else torch.zeros_like(expected)
            torch.testing.assert_close(info["physical_cube_bottom"], expected_bottom)
            torch.testing.assert_close(info["holding_delta_raw"], delta)
            torch.testing.assert_close(result, original + delta / 6)
            assert scene.calls - prior_calls == int(alpha != 0)
            if alpha == 0:
                assert torch.equal(result, original)
    return {"cpu_lanes": count, "alphas": [0, 0.5], "k1_exact_at_zero": True,
            "test": "archived normalized task methods, wxyz, force boundary, pre/post grasp"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="private k=1 task copy, or reference JSON for --self-test")
    cli.add_argument("--alpha", type=float, default=0.5)
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        print(json.dumps(self_test(args.root)))
    else:
        print("\n".join(map(str, install_reward(args.root, args.alpha))))

