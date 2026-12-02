"""Run the pinned paper learner from r4, followed by a frozen final comparison."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parent
ITERATIONS = 16
SEED = 113002


def fit():
    import torch

    from cup_reward_revision import install
    from first_update_probe import bind
    import paper_entry
    from site_runtime_entry import configure

    assert Path.cwd() == ROOT and torch.cuda.is_available()
    manifest = json.loads((ROOT/'REVISION.json').read_text())
    assert json.loads((ROOT/'NATIVE_DR.json').read_text())['passed']
    configure()
    paper_entry.prepare()
    install(manifest['focus'], paper_entry.TRAIN_ENVS)
    hook = bind(paper_entry.ppo_rgb)
    try:
        paper_entry.train(ITERATIONS, checkpoint=str(ROOT/'start_ckpt.pt'), run_seed=SEED)
    finally:
        hook.remove()


def pipeline():
    assert Path.cwd() == ROOT
    subprocess.run([sys.executable, '-B', '-u', __file__, 'fit'], check=True)
    found = list((ROOT/'runs').glob('*/final_ckpt.pt'))
    assert len(found) == 1, found
    health = [json.loads(line) for line in (ROOT/'TRAIN_HEALTH.jsonl').read_text().splitlines()]
    assert len(health) == ITERATIONS and health[-1]['steps'] == 64 * 128 * ITERATIONS
    assert health[0]['adam_updates_total'] > 0
    subprocess.run([sys.executable, '-B', '-u', 'evaluate_cups.py', str(found[0]),
                    str(ROOT/'TRAIN_CONFIG.json'), str(ROOT/'final_eval')], check=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        rc = 0
        try:
            fit()
        except BaseException:
            traceback.print_exc()
            rc = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    else:
        assert not sys.argv[1:]
        pipeline()
