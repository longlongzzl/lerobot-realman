"""Install read-only, per-lane return metrics in the existing 7009 Pick evaluation wrapper."""
import ast
import inspect
import os
from pathlib import Path
import tempfile


class _CarryEvalMetrics:
    """O(lanes) resident state; no model calls, RNG, env stepping or training-path sampling."""

    def reset(self, u):
        import torch
        self.tick = 0
        self.q_home = u._q_home.detach().clone()
        pose = u.cube_a.pose
        self.cube0 = torch.cat((pose.p.detach(), pose.q.detach()), dim=-1).clone()
        self.half = u.cube_half_sizes.detach().clone()
        self.steps = {k: torch.zeros(u.num_envs, device=u.device, dtype=torch.int32)
                      for k in ("native_stable", "strict_lift", "net_clear_break",
                                "resupport", "unstable_after_lift", "strict_home")}
        self.first_e = {k: torch.zeros_like(self.q_home[:, 0]) for k in ("native_stable", "strict_lift")}
        self.clear_run = torch.zeros_like(self.steps["strict_lift"])
        self.home_run = torch.zeros_like(self.clear_run)
        self.wrong_tick = torch.zeros_like(self.clear_run, dtype=torch.bool)

    def observe(self, tick, u, info):
        import torch
        if tick == self.tick:
            return
        if tick != self.tick + 1:
            raise ValueError("Noncontiguous return-metric sampling")
        self.tick = tick
        # u._elapsed_steps was checked against the wrapper clock at summary time.
        self.wrong_tick |= (u._elapsed_steps != tick)
        pose = u.cube_a.pose
        w, x, y, z = pose.q.detach().unbind(-1)
        vertical = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=-1)
        bottom = pose.p.detach()[:,2] - self.half*vertical.abs().sum(dim=-1)
        force = u.scene.get_pairwise_contact_forces(u.cube_a, u.table_scene.table).detach().norm(dim=-1)
        stable = info["home_stable_grasp"].detach().bool()
        clear = stable & (force < .05) & (bottom > .04)
        self.clear_run = torch.where(clear, self.clear_run + 1, 0)
        lifted = self.clear_run >= 10
        e = (u.agent.robot.get_qpos().detach()[:, :7] - self.q_home).norm(dim=-1)
        speed = u.agent.robot.get_qvel().detach()[:, :7].abs().amax(dim=-1)
        self.home_run = torch.where(lifted & (e < .20) & (speed < .20), self.home_run + 1, 0)
        home = self.home_run >= 10
        # A first later single-frame lapse invalidates uninterrupted clearance. Log contact separately.
        was_lifted = self.steps["strict_lift"] > 0
        conditions = {"native_stable":stable, "strict_lift":lifted, "strict_home":home,
                      "net_clear_break":was_lifted & ~clear, "resupport":was_lifted & (force >= .05),
                      "unstable_after_lift":was_lifted & ~stable}
        for name, condition in conditions.items():
            seen = self.steps[name]
            first = condition & (seen == 0)
            self.steps[name] = torch.where(first, tick, seen)
            if name in self.first_e:
                self.first_e[name] = torch.where(first, e, self.first_e[name])
        self.end_e = e
        self.end_clear = clear

    def summary(self, u, info, row):
        import torch
        if self.tick != 320 or self.wrong_tick.any().item():
            raise ValueError("Formal episode has invalid timing for return metrics")
        if not torch.equal(self.q_home, u._q_home):
            raise ValueError("Episode HOME target changed between reset and last native action")
        def host(v):
            return v.detach().cpu().tolist()
        steps = {k:host(v) for k,v in self.steps.items()}
        err = {k:host(v) for k,v in self.first_e.items()}
        native_home = host(info["home_current"])
        native_ever_home = host(info["home_success_ever"])
        native_held = host(info["home_held_lift"])
        held = host(self.clear_run >= 10)
        strict = host(self.home_run >= 10)
        end_error = host(self.end_e)
        q0, cube0, half = host(self.q_home), host(self.cube0), host(self.half)
        lanes = []
        for i in range(len(held)):
            s = {k:(v[i] or None) for k,v in steps.items()}
            first_grasp_e = err["native_stable"][i] if s["native_stable"] is not None else None
            first_lift_e = err["strict_lift"][i] if s["strict_lift"] is not None else None
            uninterrupted = s["strict_lift"] is not None and s["net_clear_break"] is None
            clean_ever = s["strict_home"] is not None and (s["net_clear_break"] is None or
                                                           s["strict_home"] < s["net_clear_break"])
            lanes.append(dict(lane=i, q_home=q0[i], initial_cube_xyz_wxyz=cube0[i], cube_half_size_m=half[i],
                 first_tick=s, e_at_native_stable_rad=first_grasp_e, e_at_strict_lift_rad=first_lift_e,
                 e_lift_minus_grasp_rad=(first_lift_e-first_grasp_e if first_lift_e is not None else None),
                 e_at_end_rad=end_error[i], native_held_lift_end=bool(native_held[i]),
                 native_home_end=bool(native_home[i]),native_home_ever=bool(native_ever_home[i]),
                 strict_lift_end=bool(held[i]),strict_home_end=bool(strict[i]),strict_home_ever=s["strict_home"] is not None,
                 uninterrupted_clear_end=uninterrupted, uninterrupted_home_ever=clean_ever,
                 uninterrupted_home_end=bool(strict[i]) and uninterrupted))
        keys = ("native_home_end","native_home_ever","native_held_lift_end","strict_lift_end",
                "strict_home_end","strict_home_ever","uninterrupted_clear_end","uninterrupted_home_ever","uninterrupted_home_end")
        counts = {k:sum(r[k] for r in lanes) for k in keys}
        counts.update(native_stable_ever=sum(v>0 for v in steps["native_stable"]),
                      strict_lift_ever=sum(v>0 for v in steps["strict_lift"]),
                      resupported_after_lift=sum(v>0 for v in steps["resupport"]))
        return dict(schema=1, evaluation=row["evaluation"], seed=row["seed"],
                    checkpoint_iteration=row["checkpoint_iteration"], phase=row["phase"],
                    n=len(lanes), ticks=self.tick, counts=counts, lanes=lanes)


def _instrument(source):
    class_text = inspect.getsource(_CarryEvalMetrics)
    hooks = [
        ("\ndef make(id, *a, **kw):\n", "\n"+class_text+"\n\ndef make(id, *a, **kw):\n"),
        ('    trace = BenchmarkTrace(u, HERE / "GRASP_BENCHMARK.jsonl")\n',
         '    carry_eval = _CarryEvalMetrics()\n    trace = BenchmarkTrace(u, HERE / "GRASP_BENCHMARK.jsonl")\n'),
        ("        assert torch.allclose(u._q_home, u.agent.robot.get_qpos()[:, :7], rtol=0, atol=2e-5)\n",
         "        assert torch.allclose(u._q_home, u.agent.robot.get_qpos()[:, :7], rtol=0, atol=2e-5)\n        carry_eval.reset(u)\n"),
        ("        count += 1\n", "        count += 1\n        carry_eval.observe((count-1) % 320 + 1, u, info)\n"),
        ("            ever, metrics = {}, {}\n",
         "            with (HERE/'HOME_RETURN_EVAL.jsonl').open('a') as carry_file:\n"
         "                carry_file.write(json.dumps(carry_eval.summary(u, info, row), separators=(',',':'), allow_nan=False) + '\\n')\n"
         "            ever, metrics = {}, {}\n"),
    ]
    has_class = "class _CarryEvalMetrics:" in source
    if has_class:
        if all(source.count(after)==1 for _,after in hooks):
            return source
        raise ValueError("Partial or incompatible return metrics installation")
    # Ordering constrains every hook to the pre-existing evaluation-only control path.
    anchors = ("    if u.num_envs != EVAL_ENVS:\n        return env\n", hooks[1][0],
               "        result = original_reset(**kwargs)\n", hooks[2][0],
               "        out = original_step(action)\n        info = out[-1]\n", hooks[3][0],
               "        if count % 320 == 0:\n", "            per_scene = dict(", hooks[4][0], "        return out\n")
    if any(source.count(a)!=1 for a in anchors) or [source.index(a) for a in anchors] != sorted(source.index(a) for a in anchors):
        raise ValueError("Expected the native 7009 k1 evaluation wrapper and its existing 320-step summary")
    out = source
    for before, after in hooks:
        if out.count(before)!=1:
            raise ValueError("Nonunique native evaluation installer anchor: "+before)
        out=out.replace(before, after)
    ast.parse(out)
    return out


def install_eval_metrics(root):
    """Atomic, idempotent installation. No runtime dependency on this installer after installation."""
    path=Path(root)/"train.py"
    source=path.read_text(encoding="utf-8")
    out=_instrument(source)
    if source==out:
        return False
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=".train-metrics-", suffix=".tmp", delete=False) as staged:
        name=staged.name
        try:
            staged.write(out)
        except BaseException:
            staged.close()
            Path(name).unlink()
            raise
    try:
        os.chmod(name, path.stat().st_mode)
        os.replace(name, path)
    finally:
        if Path(name).exists():
            Path(name).unlink()
    return True

