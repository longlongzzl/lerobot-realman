"""Stage one CP211 continuation under the canonical ZZ dispatcher."""
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types

root = Path('/data-training/zz/claude_robot_rl')
queue = root/'out/dispatcher_ops16'
job = 'stack_pick_grasp95_cp211_resume_zz_20261201_r1'
work = root/'out'/job
origin = 211
batch = 128*320
cap = 23_106_432
retained = 8_642_560
charged = 8_683_520
target = origin+(cap-charged)//batch
added = (target-origin)*batch
sha = 'df52e2f62ab3fa3b7dc2d5ca3801f9ebe24d9ea84dd8c3c7db50f043d81e4faa'


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    return [json.loads(line) for line in (queue/'queue.jsonl').read_text().splitlines() if line.strip()]


def assert_unique(entries):
    assert not any(item['id'] == job for item in entries)
    assert not (queue/(job+'.launch.json')).exists()
    assert not work.exists()


sys.path.insert(0, str(queue))
spec = importlib.util.spec_from_file_location('zz_dispatch_cp211',queue/'unified_dispatcher.py')
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)
entries = rows()
assert_unique(entries)
assert dispatch.mem() >= .4 and dispatch.storage_ok()
assert shutil.disk_usage(root/'out').free >= 3_000_000_000
reference = next(r for r in entries if r['id']=='stack_abs_retry_home_plus20m_zz_20261119_r1')
assert reference['status']=='completed'
python = Path(reference['command'][0])
assert python.is_file()
resources = root/'assets/reference7009/lerobot-sim2real'

with tempfile.TemporaryDirectory(prefix='.'+job+'-',dir=work.parent) as temporary:
    scratch = Path(temporary)
    stage = scratch/'ready'
    stage.mkdir()
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
        for entry in archive:
            name = Path(entry.name)
            assert entry.isfile() and not name.is_absolute() and '..' not in name.parts
            output = stage/name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as stream:
                shutil.copyfileobj(archive.extractfile(entry),stream)
    parent = read(stage/'parent_metadata.json')
    source = parent['row']
    source_files = source['transfer_manifest']
    assert source['id']=='stack_pick_grasp95_fresh_22_20261130_r1' and source['status']=='failed'
    assert parent['receipt']['observed_peak_mib']==21838
    assert set(source_files)=={str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()
                              and p.parts[-2]!='parent_artifacts' and p.name!='parent_metadata.json'}
    for name, checksum in source_files.items():
        assert digest(stage/name)==checksum, name
    original_art = stage/'parent_artifacts'
    assert read(original_art/'resume.pt.json')==parent['sidecar']==dict(sha256=sha, step=retained, iteration=origin)
    assert digest(original_art/'resume.pt')==sha
    ledger = read(original_art/'BUDGET.json')
    assert (ledger['authorized_model_step_cap'],ledger['charged_model_steps'],ledger['completed_model_steps'])==(cap, charged, retained)
    assert ledger['completed_iterations']==origin and ledger['actual_optimizer_updates']==26906
    assert len(ledger['attempts'])==origin+1
    assert {k:ledger['attempts'][-1][k] for k in ('iteration','charged')}==dict(iteration=origin+1,charged=batch)

    art = stage/'artifacts'
    art.mkdir()
    (original_art/'resume.pt').replace(stage/'inputs/resume_parent.pt')
    (original_art/'BUDGET.json').replace(art/'BUDGET.json')
    (original_art/'resume.pt.json').replace(art/'PARENT_CHECKPOINT.json')
    original_art.rmdir()
    (stage/'parent_metadata.json').replace(art/'PARENT_SOURCE_RECEIPT.json')
    adapter = types.ModuleType('adapt_resume_source')
    exec(compile(ADAPTER,'adapt_resume_source.py','exec'),adapter.__dict__)
    trainer = stage/'train_entry.py'
    trainer.write_text(adapter.continuation_source(trainer.read_text()))
    (stage/'resume_state.py').write_bytes(RESUME_STATE)
    scorer = stage/'continuation_scores.py'
    scorer.write_text(adapter.change(scorer.read_text(),'(iteration-origin) % 24','iteration % 24'))
    experiment = read(stage/'EXPERIMENT.json')
    assert experiment['authorized_model_step_cap']==cap and experiment['parent_checkpoint'] is None
    auth = dict(authorized=True,user_instruction='继续跑',parent_job=source['id'],
                authorized_model_step_cap=cap,previous_charged_steps=charged,
                added_planned_model_steps=added,planned_total_charge=charged+added)
    experiment.update(id=job,initialization='resume_full_adam_rng',parent_checkpoint=sha,
                      origin_iteration=origin,parent_job=source['id'],
                      continuation_scene_seed=(experiment['training_seed']*100000+origin+1) % 2**32,
                      authorization=auth)
    experiment['batch'].update(rounds=target,planned_model_steps=target*batch,max_optimizer_updates=target*128)
    save(stage/'EXPERIMENT.json',experiment)

    cfg = read(stage/'env_kwargs.json')
    cfg.update(background_images_dir=str(resources/'test2017'),
               table_texture_dir=str(resources/'wood_texture_650'),
               greenscreen_overlay_path=str(root/'assets/greenscreen.png'))
    assert Path(cfg['greenscreen_overlay_path']).is_file()
    order = read(stage/'ORIGINAL_SCENE_ASSET_ORDER.json')
    for field,key,extensions in (
        ('background','background_images_dir',{'.jpg','.jpeg','.png','.bmp','.webp'}),
        ('table','table_texture_dir',{'.jpg','.jpeg','.png'})):
        directory = Path(cfg[key]).resolve(strict=True)
        names = {p.relative_to(directory).as_posix() for p in directory.rglob('*')
                 if p.is_file() and p.suffix.lower() in extensions}
        assert len(names)==len(order[field]) and names==set(order[field]), (field,len(names),len(order[field]))
    save(stage/'env_kwargs.json',cfg)

    changed = {'env_kwargs.json','EXPERIMENT.json','train_entry.py','continuation_scores.py'}
    pins = {}
    for p in stage.rglob('*'):
        if not p.is_file() or art in p.parents:
            continue
        if p.suffix=='.py':
            compile(p.read_bytes(),str(p),'exec')
        name = str(p.relative_to(stage))
        pins[name] = digest(p)
        if name in source_files and name not in changed:
            assert pins[name]==source_files[name],name
    assert set(pins)-set(source_files)=={'inputs/resume_parent.pt','resume_state.py'}
    tree = ast.parse(trainer.read_bytes())
    transform = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='adapt_trainer')
    namespace = {}
    exec(compile(ast.Module(body=[transform],type_ignores=[]),str(trainer),'exec'),namespace)
    original = (stage/'trainer_parent.py').read_text()
    effective = namespace['adapt_trainer'](original)
    compile(effective,str(stage/'trainer_parent.py'),'exec')
    assert 'next_obs, infos = envs.reset(seed=_CONTINUATION_SCENE_SEED)' in effective
    assert 'total_timesteps=planned' in trainer.read_text()
    assert 'for iteration in range(_STACK_START, args.num_iterations + 1)' in effective

    env={k:v.replace(reference['workdir'],str(work)).replace(reference['id'],job) for k,v in reference['env'].items()}
    env.update(OURS_STOP_FILE=str(work/'stop_request.json'),OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    caches = {'TMPDIR':'tmp','XDG_CACHE_HOME':'cache','TORCH_HOME':'cache/torch',
              'CUDA_CACHE_PATH':'cache/cuda','MPLCONFIGDIR':'cache/matplotlib'}
    for key, relative in caches.items():
        env[key] = str(work/relative)
        (stage/relative).mkdir(parents=True,exist_ok=True)

    cpu_env = {key: value.replace(str(work),str(stage)) for key,value in env.items()}
    cpu_env['CUDA_VISIBLE_DEVICES']=''
    program = """
import inspect, json, torch
from pathlib import Path
from resume_state import ORIGIN, PARENT_UPDATES, read_parent
state=read_parent('inputs/resume_parent.pt')
ledger=json.loads(Path('artifacts/BUDGET.json').read_text())
assert state['budget']['attempts']==ledger['attempts'][:-1]
assert all(int(d['step'])==PARENT_UPDATES for d in state['optimizer']['state'].values())
from mani_skill.envs.tasks.digital_twins.base_env import BaseDigitalTwinEnv
from resume_scene_asset_order import install_reference_scene_order
install_reference_scene_order()
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True, step=state['step'], iteration=ORIGIN, cuda_initialized=False,
    previous_updates=PARENT_UPDATES, model_tensors=len(state['agent']), adam_states=len(state['optimizer']['state']),
    training_scene_asset_counts=[40670,647], torch=torch.__version__, simulator=inspect.getfile(BaseDigitalTwinEnv))))
"""
    check = subprocess.run([str(python),'-B','-c',program],cwd=stage,env=dict(os.environ,**cpu_env),
                           capture_output=True,text=True,timeout=120)
    assert check.returncode==0, check.stderr[-5000:]
    cpu = json.loads(check.stdout.strip().splitlines()[-1])
    save(art/'CPU_RESUME_PREFLIGHT.json',cpu)

    output = work/'artifacts'
    row = dict(id=job,status='queued',hold_reason='',priority=30,priority_tier_requested=2,dependencies=[],
               preferred_gpu=2,allowed_gpus=[1,2,3,4,6,7],workdir=str(work),env=env,
               command=[str(python),'-B','-u',str(work/'fresh_entry.py')],
               log=str(output/'train.log'),supervisor_log=str(output/'supervisor.log'),
               resume_checkpoint=str(output/'resume.pt'),guard_retry=True,automatic_retry=False,
               kind='bounded-training-continuation',training_steps=added,max_training_steps=added,
               max_optimizer_updates=(target-origin)*128,max_runtime_seconds=129600,
               authorized_model_step_cap=cap,initial_charged_model_steps=charged,
               model_step_ledger=str(output/'BUDGET.json'),authorization=auth,
               measured_peak_mib=21838,validated_rebuilds=0,evaluation_peak_covered=False,
               diagnostic_smoke=True,cold_start_estimate_mib=21838,
               measured_reference_scope='Source 22 process-tree peak in same schedule; ZZ runtime native qualification pending',
               transfer_manifest=pins)
    probe = dict(row)
    assert dispatch.new_budget(probe) and probe['peak_mib']>=27_230
    report = dict(id=job,status='queued',host='zz',workdir=str(work),parent=parent['sidecar'],
                  original_result='VRAM guard',parent_measured_peak_mib=21838,admission_peak_mib=probe['peak_mib'],
                  initial_charge=charged,additional_steps=added,target_steps=target*batch,target_rounds=target,
                  target_charged_steps=charged+added,original_cap=cap,cpu_preflight=cpu)
    save(art/'STAGE_RECEIPT.json',report)
    with (queue/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert_unique(rows())
        stage.replace(work)
        assert dispatch.verified(row)
        raw = (queue/'queue.jsonl').read_bytes()
        assert not raw or raw.endswith(b'\n')
        pending = queue/(job+'.stage.tmp')
        pending.write_bytes(raw+(json.dumps(row)+'\n').encode())
        pending.replace(queue/'queue.jsonl')
    print(json.dumps(report))

