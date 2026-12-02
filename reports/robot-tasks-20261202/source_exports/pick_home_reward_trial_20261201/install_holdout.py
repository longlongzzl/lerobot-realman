"""Paired, evaluation-only holdout for the 7009 k=1 and C1 Pick policies.

On 7009 using the original simulator environment:
  python install_holdout.py prepare K1_DIR C1_DIR NEW_EVAL_DIR
  python install_holdout.py run NEW_EVAL_DIR

Preparation reads the native development rows and weight files. Run uses one fresh
child process per policy with the same frozen k=1 environment and evaluation sensors.
Keep install_eval_metrics.py beside this file during preparation.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SEEDS = (942811, 942812, 942813)
ROLES = ("parent", "A", "B")
N, H, UPDATE = 32, 320, 40960
DEV_SEED = 20261010
PARENT = "8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215"
REFERENCE_ID = "ours_pick_dense_home_decay1_finetune_7009_20261201_r1"
NATIVE_OPTIMIZER = "    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)\n"


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, allow_nan=False, indent=2)


def sub_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Missing or ambiguous original simulator code: " + old[:100])
    return source.replace(old, new)


def development(root):
    native = sorted((r for r in lines(root / "HOME_EVAL_LANES.jsonl") if r["seed"] == DEV_SEED),
                    key=lambda r: r["eval_iteration"])
    expected_iterations = list(range(1, 52, 5))
    if [r["eval_iteration"] for r in native] != expected_iterations:
        raise ValueError(f"{root}: expected step zero and all ten fixed-scene checkpoints")
    if lines(root / "PPO_UPDATES.jsonl")[-1]["step"] != 50 * UPDATE:
        raise ValueError(f"{root}: missing final 2,048,000-step update")
    scores = []
    for r in native:
        if not all(len(r[k]) == N for k in ("errors", "home", "held")):
            raise ValueError("Malformed native per-lane record")
        errors = [float(e) for e in r["errors"]]
        if not all(math.isfinite(e) and e >= 0 for e in errors):
            raise ValueError("Nonfinite or negative terminal error")
        scores.append(dict(step=(r["eval_iteration"]-1)*UPDATE, iteration=r["eval_iteration"],
                           native_home=sum(r["home"]), native_held=sum(r["held"]),
                           penalized_mean=sum(min(e, 3.) if h else 3. for e,h in zip(errors,r["held"])) / N))
    floor = scores[0]["native_held"] - 2
    def rank(point):
        return (-point["native_home"], -(point["native_held"] >= floor),
                point["penalized_mean"], point["step"])
    winner = min(scores[1:], key=rank)
    pattern = ("final_ckpt.pt" if winner["step"] == 50*UPDATE
               else f"ckpt_{winner['iteration']}_success*.pt")
    weights = list(root.glob("runs/*/" + pattern))
    if len(weights) != 1:
        raise ValueError(f"{root}: expected exactly one weight matching {pattern}: {weights}")
    return dict(path=str(weights[0]), sha256=digest(weights[0]), trained_steps=winner["step"],
                winner=winner, hold_floor=floor, points=scores,
                development_source_sha256=digest(root/"HOME_EVAL_LANES.jsonl"))


def match_row(root):
    queue = root.parent / "claude_queue/queue.jsonl"
    rows = [r for r in lines(queue) if r.get("workdir") == str(root)]
    if len(rows) != 1:
        raise ValueError(f"Expected a single original job for {root}")
    return rows[0]


def prepare(a, b, destination):
    a, b, out = a.resolve(), b.resolve(), destination.resolve()
    if a == b or out in (a,b) or any(r in out.parents for r in (a,b)):
        raise ValueError("Use two distinct training roots and a fresh independent output directory")
    row = match_row(a)
    if row["id"] != REFERENCE_ID or row["status"] != "completed" or row["exit_code"] != 0:
        raise ValueError("Expected completed original k=1 job")
    if any(digest(r/"parent_model.pt") != PARENT for r in (a,b)):
        raise ValueError("A and B must share the registered parent")
    inputs = {"parent":dict(path=str(a/"parent_model.pt"),sha256=PARENT,trained_steps=0),
              "A":development(a), "B":development(b)}
    helper_src = Path(__file__).resolve().with_name("install_eval_metrics.py")
    helper_spec = importlib.util.spec_from_file_location("pick_metrics_builder", str(helper_src))
    metrics = importlib.util.module_from_spec(helper_spec)
    sys.modules[helper_spec.name] = metrics
    helper_spec.loader.exec_module(metrics)
    raw = (a/"train.py").read_text()
    measured = metrics._instrument(raw)
    measured = sub_once(measured, "from benchmark_trace import BenchmarkTrace, SCENE_SEEDS",
        "import benchmark_trace\nbenchmark_trace.SCENE_SEEDS = " + repr(SEEDS)
        + "\nfrom benchmark_trace import BenchmarkTrace, SCENE_SEEDS")
    measured = sub_once(measured, "assert '--ppo.evaluate' not in sys.argv",
                        "assert '--ppo.evaluate' in sys.argv")
    measured = sub_once(measured, "str(Path(__file__).resolve().parent / 'parent_model.pt')",
                        "os.environ['PICK_EVAL_WEIGHT']")
    measured = sub_once(measured, "HERE = Path(__file__).resolve().parent",
                        "HERE = Path(os.environ['PICK_EVAL_OUTPUT'])")
    measured = sub_once(measured, "is_relative_to(HERE / 'runtime')",
                        "is_relative_to(Path(os.environ['PICK_EVAL_REFERENCE']) / 'runtime')")
    measured = sub_once(measured, "gym.make = make\n", "gym.make = make\n"
        "from install_holdout import install_runtime_patch\ninstall_runtime_patch()\n")
    ast.parse(measured)
    runtime = a/"runtime/lerobot_sim2real/rl/ppo_rgb.py"
    runtime_text = runtime.read_text()
    ast.parse(patch_ppo(runtime_text))
    command = list(row["command"])
    def arg(flag):
        matches = [s for s in command if s.split('=')[0] == flag]
        if len(matches) != 1:
            raise ValueError("Missing/duplicate PPO parameter " + flag)
        return matches[0]
    if arg("--ppo.num_eval_envs") != "--ppo.num_eval_envs=32" or arg("--ppo.num-eval-steps") != "--ppo.num-eval-steps=320":
        raise ValueError("Reference evaluation is not 32 by 320")
    if "--ppo.no-capture-video" not in command or "--ppo.evaluate" in command:
        raise ValueError("Unexpected reference train command")
    command[command.index(arg("--ppo.num_envs"))] = "--ppo.num_envs=1"
    command[command.index(arg("--ppo.num-steps"))] = "--ppo.num-steps=1"
    command[command.index(arg("--ppo.num_minibatches"))] = "--ppo.num_minibatches=1"
    command[command.index(arg("--ppo.checkpoint"))] = "--ppo.checkpoint=ROLE_WEIGHT"
    command[command.index(str(a/"train.py"))] = str(out/"holdout_entry.py")
    command.append("--ppo.evaluate")
    out.mkdir(parents=True, exist_ok=False)
    (out/"holdout_entry.py").write_text(measured)
    (out/"install_holdout.py").write_bytes(Path(__file__).read_bytes())
    manifest = dict(schema=1, reference=str(a), candidate=str(b), seeds=list(SEEDS),
                    n=N, horizon=H, lane_controls=3*len(SEEDS)*N*H, optimizer_updates=0,
                    command=command, role_weights=inputs, source_job_id=row["id"],
                    ppo_sha256=digest(runtime), native_entry_sha256=digest(a/"train.py"),
                    frozen_entry_sha256=digest(out/"holdout_entry.py"))
    write_new(out/"HOLDOUT_PLAN.json", manifest)
    print(json.dumps({role: (info['trained_steps'], info['sha256']) for role,info in inputs.items()}))


def patch_ppo(source):
    start = "    agent = Agent(\n"
    ix = source.index(NATIVE_OPTIMIZER)
    # Match the optimizer in train() and install only AFTER native eval policy construction.
    if source.rfind("def train(args: PPOArgs):", 0, ix) < 0 or source.rfind(start, 0, ix) < 0:
        raise ValueError("Missing native Agent construction")
    hook = ("    if not args.evaluate:\n"
            "        raise RuntimeError('This isolated runner only supports --ppo.evaluate')\n"
            "    if gym_utils.find_max_episode_steps_value(eval_envs._env) != 320:\n"
            "        raise RuntimeError('Native evaluation horizon changed')\n"
            "    from install_holdout import evaluate_role\n"
            "    try:\n"
            "        evaluate_role(agent, eval_envs, args.env_id, get_infos, device)\n"
            "    finally:\n"
            "        eval_envs.close()\n"
            "        envs.close()\n"
            "    return\n")
    return sub_once(source, NATIVE_OPTIMIZER, hook + NATIVE_OPTIMIZER)


def install_runtime_patch():
    name = "lerobot_sim2real.rl.ppo_rgb"
    expected = Path(os.environ["PICK_EVAL_REFERENCE"])/"runtime/lerobot_sim2real/rl/ppo_rgb.py"
    spec = importlib.util.find_spec(name)
    if not spec or Path(spec.origin).resolve() != expected.resolve() or name in sys.modules:
        raise RuntimeError("Original simulator PPO source was not selected exclusively")
    if digest(expected) != os.environ["PICK_EVAL_PPO_SHA"]:
        raise RuntimeError("PPO source changed after preparation")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(patch_ppo(expected.read_text()), str(expected), "exec"), mod.__dict__)


def snapshot(env, obs):
    import torch
    u = env.base_env
    def cpu(x):
        if not torch.isfinite(x).all():
            raise RuntimeError("Nonfinite reset state")
        return x.detach().cpu().tolist()
    arm = u.agent.controller.controllers['arm']
    grip = u.agent.controller.controllers['gripper']
    def state(actor):
        return torch.cat((actor.pose.p, actor.pose.q, actor.linear_velocity, actor.angular_velocity), dim=-1)
    vals = {"q_home":u._q_home, "qpos":u.agent.robot.get_qpos(), "qvel":u.agent.robot.get_qvel(),
            "arm_target":arm._target_qpos, "gripper_qpos":grip.qpos,
            "cube":state(u.cube_a), "half_size":u.cube_half_sizes,
            "base_pose":u.agent.robot.pose.raw_pose, "tcp_pose":u.agent.tcp.pose.raw_pose}
    # Record image/actor input identity; physical reset acceptance is independent of rendering precision.
    obs_sha = {}
    def record(name, value):
        if isinstance(value, dict):
            for child, subvalue in value.items():
                record(name + "/" + child, subvalue)
            return
        t = torch.as_tensor(value).detach().cpu().contiguous()
        obs_sha[name] = hashlib.sha256(t.numpy().tobytes()).hexdigest()
    record("obs", obs)
    return {"physical":{k:cpu(v) for k,v in vals.items()}, "observation_sha256":obs_sha}


def evaluate_role(agent, env, env_id, get_infos, device):
    import random
    import numpy as np
    import torch
    out = Path(os.environ["PICK_EVAL_OUTPUT"])
    weight = Path(os.environ["PICK_EVAL_WEIGHT"])
    if digest(weight) != os.environ["PICK_EVAL_WEIGHT_SHA"]:
        raise RuntimeError("Selected checkpoint SHA changed")
    agent.load_state_dict(torch.load(weight, map_location=device, weights_only=True), strict=True)
    agent.eval()
    with torch.no_grad():
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            obs, info = env.reset(seed=seed, options={"reconfigure":True})
            state = snapshot(env, obs)
            write_new(out/f"initial_{seed}.json", state)
            for _ in range(H):
                action = agent.get_action(obs, private_state=get_infos(env_id, info),
                                          deterministic=True, alpha=1.0)
                obs, _, _, _, info = env.step(action)
            row = lines(out/"HOME_RETURN_EVAL.jsonl")[-1]
            if (row["seed"] != seed or row["n"] != N or row["ticks"] != H
                    or [x['lane'] for x in row['lanes']] != list(range(N))):
                raise RuntimeError("Native wrapper did not evaluate the requested scene")
            print("PICK_HOLDOUT_SCENE", seed, row["counts"], flush=True)


def flatten(values):
    if isinstance(values, list):
        for v in values:
            yield from flatten(v)
    else:
        yield float(values)


def aggregate(plan, out):
    reports = {role:lines(out/role/"HOME_RETURN_EVAL.jsonl") for role in ROLES}
    by_role = {r:[] for r in ROLES}
    matching = []
    for role, rows in reports.items():
        if [x["seed"] for x in rows] != list(SEEDS):
            raise ValueError(f"{role}: missing, duplicated, or mislabeled holdout scenes")
    for pos, seed in enumerate(SEEDS):
        ref = read(out/"parent"/f"initial_{seed}.json")
        for role in ROLES:
            initial = read(out/role/f"initial_{seed}.json")
            if initial["physical"].keys() != ref["physical"].keys():
                raise ValueError("Initial-state keys differ")
            deviations = {}
            for key, expected in ref["physical"].items():
                x, y = list(flatten(expected)), list(flatten(initial["physical"][key]))
                if not x or len(x) != len(y):
                    raise ValueError(f"Mismatched physical state shape: {key}")
                deviations[key] = max(abs(a-b) for a,b in zip(x,y))
            mismatch = {key:v for key,v in deviations.items() if v > 1e-5}
            matching.append(dict(seed=seed, role=role, max_abs_deviation=deviations,
                                 observations_exact=initial["observation_sha256"] == ref["observation_sha256"]))
            if mismatch:
                raise ValueError(f"Physical reset mismatch {role}/{seed}: {mismatch}")
            for lane in reports[role][pos]["lanes"]:
                ticks = lane["first_tick"]
                natural = bool(lane["strict_home_end"] and ticks["strict_lift"] is not None
                          and ticks["resupport"] is None and ticks["unstable_after_lift"] is None)
                by_role[role].append(dict(seed=seed,lane=lane["lane"],native_home_end=lane["native_home_end"],
                    strict_home_end=lane["strict_home_end"], native_hold_end=lane["native_held_lift_end"],
                    strict_lift_ever=ticks["strict_lift"] is not None, strict_lift_end=lane["strict_lift_end"],
                    no_resupport_after_lift=ticks["strict_lift"] is not None and ticks["resupport"] is None,
                    continuous_clear_end=lane["uninterrupted_clear_end"], clean_home_end=natural,
                    continuous_clear_home_end=lane["uninterrupted_home_end"],
                    strict_home_ever=lane["strict_home_ever"], e_end=lane["e_at_end_rad"],
                    e_lift_minus_grasp=lane["e_lift_minus_grasp_rad"]))
    totals = {}
    for role, episodes in by_role.items():
        flags = [k for k,v in episodes[0].items() if isinstance(v,bool)]
        counts = {k:sum(row[k] for row in episodes) for k in flags}
        grouped = {str(seed):{k:sum(r[k] for r in episodes if r["seed"]==seed) for k in flags} for seed in SEEDS}
        totals[role] = dict(n=len(episodes), counts=counts, by_seed=grouped)
    paired = {}
    for other in ("parent","A"):
        paired[other+"_vs_B"] = {}
        for metric in ("clean_home_end","continuous_clear_home_end","strict_home_end","native_hold_end"):
            a, b = by_role[other], by_role["B"]
            cells = {"both":0,"only_"+other:0,"only_B":0,"neither":0}
            for l, r in zip(a,b):
                if (l["seed"],l["lane"]) != (r["seed"],r["lane"]):
                    raise ValueError("Lane order mismatch")
                cells["both" if l[metric] and r[metric] else "only_"+other if l[metric]
                      else "only_B" if r[metric] else "neither"] += 1
            paired[other+"_vs_B"][metric] = cells
    write_new(out/"HOLDOUT_RESULT.json", dict(schema=1, seeds=SEEDS, selection=plan["role_weights"],
        lane_controls=plan["lane_controls"], optimizer_updates=0, normalization="all natural starts",
        initial_state_comparison=matching, results=totals, paired=paired, lanes=by_role))


def run(out):
    out = out.resolve()
    plan = read(out/"HOLDOUT_PLAN.json")
    a = Path(plan["reference"])
    original = match_row(a)
    if digest(out/"holdout_entry.py") != plan["frozen_entry_sha256"]:
        raise RuntimeError("Holdout entry differs from plan")
    for role in ROLES:
        role_dir = out/role
        complete = role_dir/"HOLDOUT_ROLE_COMPLETE.json"
        if complete.is_file():
            receipt = read(complete)
            if receipt["sha256"] != plan["role_weights"][role]["sha256"] or receipt["count"] != len(SEEDS):
                raise RuntimeError("Conflicting previous role completion")
            continue
        role_dir.mkdir(exist_ok=True)
        if any(role_dir.iterdir()):
            raise RuntimeError(f"Incomplete previous run in {role_dir}. Preserve it and use a fresh output directory.")
        for name in ("tmp","cache"):
            (role_dir/name).mkdir()
        src = plan["role_weights"][role]
        cmd = ["--ppo.checkpoint="+src["path"] if v=="--ppo.checkpoint=ROLE_WEIGHT" else v
               for v in plan["command"]]
        env = dict(os.environ)
        env.update(original["env"])
        for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES"):
            if k in os.environ:
                env[k] = os.environ[k]
        env.update(PICK_EVAL_REFERENCE=str(a),PICK_EVAL_OUTPUT=str(role_dir),
                   PICK_EVAL_PPO_SHA=plan["ppo_sha256"],PICK_EVAL_WEIGHT=src["path"],
                   PICK_EVAL_WEIGHT_SHA=src["sha256"],FLEET_PHASE="heldout",FLEET_EVAL_SEED=str(DEV_SEED),
                   FLEET_METRICS=str(role_dir/"fleet_metrics.jsonl"),FLEET_EVAL_ENVS=str(N),
                   TMPDIR=str(role_dir/"tmp"),XDG_CACHE_HOME=str(role_dir/"cache"),
                   PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join([str(out),str(a),str(a/"runtime"),env.get("PYTHONPATH","")]))
        with (role_dir/"eval.log").open("x") as f:
            subprocess.run(cmd, env=env, cwd=role_dir, stdin=subprocess.DEVNULL,
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        reports = lines(role_dir/"HOME_RETURN_EVAL.jsonl")
        if [x["seed"] for x in reports] != list(SEEDS):
            raise RuntimeError(f"Incomplete holdout: {role}")
        write_new(complete, {"sha256":src["sha256"],"count":len(reports)})
    if not (out/"HOLDOUT_RESULT.json").exists():
        aggregate(plan,out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op",required=True)
    pre = sub.add_parser("prepare")
    for k in ("k1","c1","out"):
        pre.add_argument(k,type=Path)
    sub.add_parser("run").add_argument("out",type=Path)
    args = parser.parse_args()
    if args.op == "prepare":
        prepare(args.k1,args.c1,args.out)
    else:
        run(args.out)


if __name__ == "__main__":
    main()
