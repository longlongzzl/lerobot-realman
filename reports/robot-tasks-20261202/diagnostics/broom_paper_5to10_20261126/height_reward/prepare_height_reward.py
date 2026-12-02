"""Stage an isolated height-reward variant from the pinned 5–10 cm terminal experiment."""
import ast
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def replace_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f'Unexpected source in {path}: {old}')
    source = source.replace(old, new)
    ast.parse(source)
    path.write_text(source)


def prepare(parent, target, manifest):
    if target.exists():
        raise FileExistsError(target)
    stage = target.with_name(target.name + '.preparing')
    stage.mkdir()
    for name, expected in manifest.items():
        if name in {'BUDGET.json', 'RELEASE.json', 'CPU_STAGE.json', 'NATIVE_2222_ENV.json', 'PROGRESS_READY.json'}:
            continue
        src = parent/name
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Pinned source changed: {name}')
        dst = stage/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == '.pt':
            os.link(src, dst)
        elif src.suffix == '.json' and src.parent == parent:
            dst.write_text(src.read_text().replace(str(parent), str(target)).replace(parent.name, target.name))
        else:
            shutil.copy2(src, dst)
    shutil.copy2(HERE/'brush_height_reward.py', stage/'brush_height_reward.py')
    replace_once(stage/'train.py', 'from terminal_sweep_reward import install as install_terminal\ninstall_terminal(paper_env.BroomS2PaperDREnv)',
                 'from brush_height_reward import install as install_height_reward\ninstall_height_reward(paper_env.BroomS2PaperDREnv)')
    checks = stage/'trial_geometry_preflight.py'
    replace_once(checks, "    assert torch.equal(dense,terms['terminal_only_reward'])",
                 "    assert torch.equal(dense,terms['terminal_only_reward'])\n    dense = dense - terms['brush_height_charge']")
    hooks = stage/'ablation_hooks.py'
    replace_once(hooks, "                assert torch.equal(out[1].reshape(-1)*20,dense.reshape(-1))",
                 "                dense = dense - t['brush_height_charge']\n                assert torch.allclose(out[1].reshape(-1),dense.reshape(-1)/20,rtol=1e-5,atol=1e-6)")
    replace_once(hooks, '        rows=[dict(env=i,success=bool(success[i]),',
                 "        from brush_height_reward import FREE_HEIGHT_M\n"
                 "        height_col = trace[0]['reward_term_keys'].index('bristle_height_m')\n"
                 "        heights = torch.stack([t['reward_term_values'][:, height_col] for t in trace])\n"
                 "        peaks = [float(heights[:end['step'], i].max()) for i, end in enumerate(terminals)]\n"
                 "        rows=[dict(env=i,success=bool(success[i]),peak_bristle_height_m=peaks[i],\n"
                 "                   sweep_within_height=bool(success[i]) and peaks[i]<=FREE_HEIGHT_M,")
    replace_once(hooks, "                  success=sum(x['successes'] for x in results),",
                 "                  sweeps_within_height=sum(e['sweep_within_height'] for x in results for e in x['episodes']),\n"
                 "                  success=sum(x['successes'] for x in results),")
    plan_path = stage/'TRAINING_PLAN.json'
    plan = json.loads(plan_path.read_text())
    assert plan['group_root'] == str(target) and plan['parent_iteration'] == 753
    assert plan['reward_repair'] == 'terminal' and plan['detector'] == 'old' and not plan['retry_reaim']
    plan.update(experiment='terminal_with_peak_bristle_height_cost', reward_repair='terminal_with_height',
                keep_original_reward_action_PPO=False, user_authority='2026-11-29 prepare and validate reward revision')
    plan_path.write_text(json.dumps(plan, indent=2))
    for name in ('checks','tmp','learner','native_readbacks','cache'):
        (stage/name).mkdir(exist_ok=True)
    stage.rename(target)
