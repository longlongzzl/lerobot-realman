"""Measure lift and completion with the saved policy on the same fixed scenes."""
from pathlib import Path
import hashlib
import json
import random

import eval_trial_outcomes as scoring

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts'


def probe(agent, env, iteration, origin, target):
    startup = iteration == origin+1
    if not startup and iteration != target and (iteration-origin) % 24:
        return
    import numpy as np
    import torch

    final = iteration == target
    final_seeds = 1 if target <= 3 else 8
    cases = {'normal': range(41001, 41001+final_seeds if final else 41002 if startup else 41005)}
    if final:
        cases['empty'] = range(42001, 42001+final_seeds)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(),
           np.random.get_state(), random.getstate())
    original_state = (agent.training, env.auto_reset, env.unwrapped._new_curriculum)
    checkpoint = json.loads((OUT/'resume.pt.json').read_text())
    assert checkpoint['iteration'] == iteration
    agent.eval()
    env.auto_reset = False
    env.unwrapped._collect_evaluation_telemetry = True
    rows = []
    try:
        for mode, seeds in cases.items():
            if mode == 'empty':
                path = ROOT/'inputs/heldout_empty.pt'
                bank_info = json.loads((ROOT/'HELDOUT_EMPTY_BANK.json').read_text())
                assert hashlib.sha256(path.read_bytes()).hexdigest() == bank_info['heldout_empty_sha256']
                env.unwrapped._new_bank = torch.load(path, map_location=env.unwrapped.device, weights_only=False)
            for seed in seeds:
                obs, info, _, rgb = scoring.reset_seed(torch, np, env, mode, seed)
                counts, details = scoring.run_episode(torch, agent, env, info, obs, mode)
                rows.append(dict(mode=mode, seed=seed, initial_rgb_sha256=rgb, counts=counts, details=details))
    finally:
        agent.train(original_state[0])
        env.auto_reset = original_state[1]
        env.unwrapped._new_curriculum = original_state[2]
        env.unwrapped._evaluation_empty_only = False
        env.unwrapped._collect_evaluation_telemetry = False
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state_all(rng[1])
        np.random.set_state(rng[2])
        random.setstate(rng[3])
    totals = {}
    for mode in cases:
        selected = [row['counts'] for row in rows if row['mode'] == mode]
        totals[mode] = {k: sum(row[k] for row in selected) for k in selected[0]}
    if final:
        assert totals['normal']['episodes'] == totals['empty']['episodes'] == 32*final_seeds
    else:
        assert totals['normal']['episodes'] == (32 if startup else 128)
    result = dict(iteration=iteration, retained_model_steps=iteration*(128*96),
                  added_retained_model_steps=(iteration-origin)*(128*96), checkpoint=checkpoint,
                  normal_start_uses_no_bank=True, deterministic=True, evaluation_optimizer_updates=0,
                  startup_check=startup,
                  scoring_controls=sum(item['episodes'] for item in totals.values())*320,
                  totals=totals, per_seed=rows)
    path = OUT/('FINAL_EVALUATION.json' if final else f'evaluation_{iteration}.json')
    scoring.save(path,result)
    print('STACK_PHASE_EVALUATION '+json.dumps({k:v for k,v in result.items() if k!='per_seed'}),flush=True)
