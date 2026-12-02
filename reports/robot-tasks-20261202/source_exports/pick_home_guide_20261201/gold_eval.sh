#!/usr/bin/env bash
# Original 22 simulator, one deterministic 32-lane evaluation. No scheduler or training call.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash gold_eval.sh <scene_seed> <new_output_directory>' >&2
  exit 2
fi
exec /home/lpy/anaconda3/envs/maniskill3/bin/python -B - "$1" "$2" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

seed = int(sys.argv[1])
out = Path(sys.argv[2]).expanduser().resolve()
project = Path('/home/lpy/lerobot-sim2real')
exp = project / 'experiments'
reference = exp / 'pickcube_E_refhome_20261022'
restore = exp / 'pickcube_E_restore_hold_home_20261019'
stage = exp / 'home_return_20261023/e/recovery_20261025'
gold = stage / 'reflong/latest_ckpt.pt'
entry = stage / 'e_std_train.py'
config = stage / 'std_env_config.json'
visual = stage / 'std_camera_dr_v1.json'
if out == stage or stage in out.parents:
    raise SystemExit('Choose a new output directory outside the historical recovery folder.')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

pins = {
    gold: '0536c20757dc0cc8fa38b0d3b97a0bbe224de9999c8ba26ae4102448dfc24b30',
    entry: '3550f80a986fc41863d33667647d4ed32c8202c683f6172d7245570da7a4f8fc',
    visual: '03e5d07d0ff61c835d843f5be514103df03ad83443fdb09cc9974f326cfa5c95',
    config: '97a07e2bdb68e0df312ca75cf9bc57841efcde5d3cfde7aed9f6b9d57716743e',
    exp / 'pickcube_home_reference_long_20261014/train.py': '85a1b67d8dce3483370ba1e5b8c030e73c63bfa0bf3e5a7ae07db614f1618a75',
    exp / 'pickcube_E_home_pair_20261012/home_logic.py': '3f362dd187eebfbd5963350268ddec1e603d4e86020364c3859882594f3b8965',
    exp / 'pickcube_E_home_pair_20261012/home_task.py': 'c2675836cb885080203590c17d5d6d2c1d5c806072b4aff0de317f4b12b4f0df',
}
for path, expected in pins.items():
    if sha(path) != expected:
        raise SystemExit(f'Historical hash mismatch: {path}')

status = json.loads((reference / 'status_A.json').read_text())
base = status['results']['baseline']['command'][3:]
if base.count('--ppo.evaluate') != 1 or '--ppo.no-partial-reset' not in base:
    raise SystemExit('Historical baseline does not contain the expected evaluation flags.')
name = f'GoldEval_{seed}_{uuid.uuid4().hex[:12]}'
replacements = {
    '--ppo.checkpoint': str(gold),
    '--ppo.exp-name': name,
    '--env-kwargs-json-path': str(config),
}
args = list(base)
for flag, value in replacements.items():
    positions = [i for i, arg in enumerate(base) if arg.startswith(flag + '=')]
    if len(positions) != 1:
        raise SystemExit(f'Expected one {flag} in historical evaluation arguments.')
    args[positions[0]] = flag + '=' + value

old_job = exp / 'pickcube_E_full_visual_dr_20261015/scratch2930_lr1e4/job.json'
old_env = json.loads(old_job.read_text())['environment']
env = dict(os.environ, **old_env)
# Respect an explicit caller GPU allocation. Historical 22 default is GPU0 by UUID.
gpu = os.environ.get('CUDA_VISIBLE_DEVICES', 'GPU-31cfeec2-d467-3b7a-1ad4-f29cd58de446')
env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1', NO_ALBUMENTATIONS_UPDATE='1',
           PYTHONPATH=':'.join([str(stage), str(reference), str(restore), old_env['PYTHONPATH']]),
           HOME_PHASE='final_fixed', HOME_EVAL_SEED=str(seed), HOME_BASELINE='{}',
           HOME_METRICS=str(out / 'evaluations.jsonl'), TMPDIR=str(out / 'tmp'),
           XDG_CACHE_HOME=str(out / 'cache'), REFHOME_VARIANT='ref',
           STD_JSON_SHA256=pins[visual], STD_NO_AUG='0', STD_OLD_LIGHT='0', E_SPAWN='rect',
           STD_ENV_CONFIG=str(config), STD_MANIFEST=str(out / 'manifest.json'),
           HOME_COV='0', HOME_PULL='0', HOME_WARMUP_CLIPS='0', HOME_GROUP_CLIP='1',
           HOME_GN_LOG=str(out / 'grad_norms.jsonl'), HOME_RECOVERY_DIR=str(out),
           OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')

out.mkdir(parents=True, exist_ok=False)
(out / 'tmp').mkdir()
(out / 'cache').mkdir()
cmd = [sys.executable, '-u', str(entry), *args]
(out / 'eval_invocation.json').write_text(json.dumps({
    'cwd': str(project), 'command': cmd, 'seed': seed, 'gpu': gpu,
    'inputs_sha256': {str(path): digest for path, digest in pins.items()},
}, indent=2))
print(f'Writing evaluation output in {out}', flush=True)
with (out / 'eval.log').open('x') as log:
    subprocess.run(cmd, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
rows = [json.loads(line) for line in (out / 'evaluations.jsonl').read_text().splitlines() if line]
if len(rows) != 1:
    raise SystemExit('Expected exactly one evaluation.')
row = rows[0]
trace = json.loads((out / 'evaluations_trace_1.json').read_text())
manifest = json.loads((out / 'manifest.json').read_text())
if not (row['seed'] == seed and row['n'] == 32 and row['phase'] == 'final_fixed'
        and row['intervention'] is False and row['intervention_count'] == 0
        and len(trace) == 320 and all(len(t['home_current']) == 32 for t in trace)
        and sum(trace[-1]['home_current']) == row['counts']['home_current']
        and manifest.get('all_checks_pass') is True
        and 'REFERENCE_PPO_RETURNED_SUCCESSFULLY' in (out / 'eval.log').read_text()):
    raise SystemExit('Incomplete evaluation. Inspect the new evaluation folder.')
print(json.dumps({'seed': seed, 'episodes': 32, 'steps': len(trace), 'counts': row['counts']}))
PY
