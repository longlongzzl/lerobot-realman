"""Register one bounded Pick simulation fine-tune against the archived k=1 control."""
from pathlib import Path
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

BASE = Path('/myhome/lpy/claude_exp_queue_20261027')
QUEUE = BASE / 'claude_queue'
CONTROL_ID = 'ours_pick_dense_home_decay1_finetune_7009_20261201_r1'
JOB_ID = 'ours_pick_home_liftshare_7009_20261201_r1'
ROOT = BASE / 'pick_home_liftshare_7009_20261201_r1'
PARENT_SHA = '8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215'
EXPECTED_STEPS = 2048000
sys.path.insert(0, str(QUEUE))
import unified_dispatcher as scheduler


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    return [json.loads(line) for line in (QUEUE/'queue.jsonl').read_text().splitlines() if line.strip()]


def stage():
    records = rows()
    prior = next((r for r in records if r['id'] == JOB_ID), None)
    if prior:
        assert prior['workdir'] == str(ROOT) and prior['model_training_cap'] == EXPECTED_STEPS
        print(json.dumps({'id': JOB_ID, 'status':prior['status'], 'existing':True}))
        return
    control = next(r for r in records if r['id'] == CONTROL_ID)
    assert control['status'] == 'completed' and control['exit_code'] == 0 and control['gpu'] == 1
    assert scheduler.storage_ok() and control['model_training_cap'] == EXPECTED_STEPS
    assert control['short_total_evaluation_lane_controls'] == 133120
    source = Path(control['workdir'])
    assert sha(source/'parent_model.pt') == PARENT_SHA
    marker = ROOT/'LIFTSHARE_STAGE_OWNER.json'
    if ROOT.exists():
        assert marker.is_file() and json.loads(marker.read_text()) == {'owned_by': JOB_ID}
        assert not (ROOT/'train.log').exists() and not (ROOT/'FINETUNE_INITIALIZATION.json').exists()
    else:
        ROOT.mkdir()
        marker.write_text(json.dumps({'owned_by': JOB_ID}))
    for name in ('tmp','cache','manifest'):
        (ROOT/name).mkdir(exist_ok=True)
    files = ['train.py','task.py','grasp_only.py','parent_v35.py','env_config.json','benchmark_trace.py',
             'reflong_retry_tracker.py','reflong_grasp_reward.py','pick_carry_home_reward.py','dense_episode_home.py']
    for name in files:
        shutil.copyfile(source/name,ROOT/name)
    if not (ROOT/'parent_model.pt').exists():
        shutil.copyfile(source/'parent_model.pt',ROOT/'parent_model.pt')
    assert sha(ROOT/'parent_model.pt') == PARENT_SHA
    shutil.copytree(source/'runtime',ROOT/'runtime',symlinks=True,dirs_exist_ok=True)
    runtime_files = [p for p in (ROOT/'runtime').rglob('*.py') if p.is_file()]
    assert len(runtime_files) > 500 and all(sha(p) == sha(source/p.relative_to(ROOT)) for p in runtime_files)
    for name, code in INSTALLERS.items():
        ast.parse(code)
        (ROOT/name).write_text(code,encoding='utf-8')
    sys.path.insert(0, str(ROOT))
    from install_reward import install_reward
    from install_eval_metrics import install_eval_metrics
    install_reward(ROOT, alpha=0.5)
    install_eval_metrics(ROOT)
    assert all(sha(ROOT/f) == sha(source/f) for f in files if f not in ('train.py','task.py'))
    for name in ('train.py','task.py'):
        assert sha(ROOT/name) != sha(source/name)
    plan = json.loads((source/'FINETUNE_PLAN.json').read_text())
    assert plan['parent_sha256'] == PARENT_SHA and plan['new_ppo_steps'] == EXPECTED_STEPS
    assert plan['lr'] == 0.00002 and plan['fixed_eval_every_steps'] == 204800
    plan.update(comparison_job=CONTROL_ID,lift_share_alpha=.5,home_distance_decay=1.,
                post_acquisition='first grasp_ever; same contact and action semantics',
                development_seed=20261010,fresh_paired_evaluation_seeds=[942811,942812,942813],
                selection='nonzero checkpoints; native HOME count, hold >= step0 minus 2, then lowest mean capped distance across 32 (3 rad when not held), earliest on tie')
    (ROOT/'FINETUNE_PLAN.json').write_text(json.dumps(plan,indent=2))
    def relabel(value):
        return value.replace(str(source),str(ROOT)).replace(CONTROL_ID,JOB_ID)
    cmd = [relabel(x) for x in control['command']]
    env = {k:relabel(v) for k,v in control['env'].items()}
    assert '--ppo.checkpoint='+str(ROOT/'parent_model.pt') in cmd
    assert all(str(source) not in v and CONTROL_ID not in v for v in cmd+list(env.values()))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    cpu_code = """
import json, torch, task
from pathlib import Path
from dense_episode_home import dense_held_home
assert task.CONTROL == 'absolute' and task.REWARD == 'reflong_full_hold'
assert not torch.cuda.is_initialized()
e=torch.tensor([.2,2.68])
torch.testing.assert_close(dense_held_home(torch.tensor([True,True]),torch.ones(2),e),6*torch.exp(-e))
print(json.dumps({'baseline_decay':1,'task':task.REWARD,'cpu':True}))
"""
    check = subprocess.run([cmd[0],'-B','-c',cpu_code],cwd=ROOT,env={**os.environ,**env,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    (ROOT/'CPU_PREFLIGHT.json').write_text(json.dumps({'rc':check.returncode,'stdout':check.stdout[-2000:],'stderr':check.stderr[-2000:]}))
    if check.returncode:
        raise RuntimeError(check.stderr[-2500:])
    pins = {str(p.relative_to(ROOT)):sha(p) for p in list(ROOT.iterdir())+runtime_files if p.is_file()}
    keys = ('host','owner','method','seed','priority','priority_tier_requested','reference_only','current_training_peak_pending',
            'validated_rebuilds','evaluation_peak_covered','original_budget_steps','model_training_cap','segment_training_steps',
            'model_total_iterations','parallel_envs','num_steps','num_minibatches','no_resume_from_foreign_checkpoint',
            'continuous_single_task','guard_retry','automatic_retry','output_ceiling_bytes','max_runtime_seconds',
            'short_total_evaluation_lane_controls')
    row = {k:control[k] for k in keys}
    row.update(id=JOB_ID,status='queued',task='PickCube continuous lift reward allocated to held HOME progress',
               task_version='Fleet8-k1-liftshare-0.5', dependencies=[], allowed_gpus=[1],preferred_gpu=1,
               require_empty_gpu=True,command=cmd,env=env,workdir=str(ROOT),log=str(ROOT/'train.log'),
               supervisor_log=str(ROOT/'supervisor.log'),transfer_manifest=pins,resume_checkpoint=str(ROOT/'unused.pt'),
               released_at=time.time(),measured_peak_mib=control['observed_peak_mib'],
               reference_peak_evidence='Same GPU / model / PPO recipe, source '+CONTROL_ID)
    assert scheduler.verified(row) and scheduler.new_budget(row)
    with (QUEUE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=rows()
        assert not any(r['id']==JOB_ID for r in current)
        tmp=QUEUE/(JOB_ID+'.stage.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in current+[row]))
        tmp.replace(QUEUE/'queue.jsonl')
    print(json.dumps(dict(id=JOB_ID,status='queued',parent=PARENT_SHA,control=CONTROL_ID,steps=EXPECTED_STEPS,
                          runtime_files=len(runtime_files),cpu=json.loads(check.stdout.splitlines()[-1]))))


stage()

