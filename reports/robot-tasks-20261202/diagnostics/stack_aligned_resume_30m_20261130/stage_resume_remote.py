"""Stage and register the single Stack continuation on its original host."""
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

PROJECT = Path("/myhome/lpy/claude_exp_queue_20261027")
QUEUE = PROJECT / "claude_queue"
SOURCE_ID = "stack_capture_aligned_fresh_7009_20261127_r1"
JOB = "stack_capture_aligned_resume_30m_7009_20261130_r1"
WORK = PROJECT / JOB
ART = WORK / "artifacts"
CAP = 30_000_000
ORIGIN = 244
BATCH = 128 * 96
TARGET = CAP // BATCH
PARENT_SHA = "9ee2d0824fe46ca2a144130b22f2b8bb20f72514fb850fd1420995f3b4a529fb"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    return [json.loads(line) for line in (QUEUE / "queue.jsonl").read_text().splitlines() if line.strip()]


spec = importlib.util.spec_from_file_location("queue_probe", QUEUE / "unified_dispatcher.py")
dispatcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatcher)
assert dispatcher.mem() >= .4 and dispatcher.storage_ok()
assert shutil.disk_usage(PROJECT).free >= 3_000_000_000

entries = rows()
assert not any(item["id"] == JOB for item in entries)
assert not any(item["id"].startswith("stack_capture_aligned_resume_30m_") and item["status"] in ("queued","running","starting")
               and not item.get("hold_reason") for item in entries)
parent = next(item for item in entries if item["id"] == SOURCE_ID)
receipt = read(QUEUE / (SOURCE_ID + ".result.json"))
assert receipt["status"] == parent["status"] == "completed" and receipt["exit_code"] == 0
source = Path(parent["workdir"])
assert source == PROJECT / SOURCE_ID
old_art = source / "artifacts"
sidecar = read(old_art / "resume.pt.json")
checkpoint = old_art / "resume.pt"
assert sidecar == dict(sha256=PARENT_SHA, step=ORIGIN*BATCH, iteration=ORIGIN)
assert sha(checkpoint) == PARENT_SHA and read(old_art / "FINAL_EVALUATION.json")["checkpoint"] == sidecar
ledger = read(old_art / "BUDGET.json")
assert ledger["charged_model_steps"] == ledger["completed_model_steps"] == ORIGIN*BATCH
assert ledger["actual_optimizer_updates"] == 62464 and ledger["completed_iterations"] == ORIGIN
assert len(ledger["attempts"]) == ORIGIN
assert read(old_art / "TRAINING_COMPLETE.json")["optimizer_updates"] == ledger["actual_optimizer_updates"]
assert read(old_art / "HOST_DR_REBUILD_AUDIT.json")["passed"]
assert read(old_art / "NATIVE_PREFLIGHT.json")["rebuilds"] == 8
assert read(old_art / "REUSED_RESET_PREFLIGHT.json")["completed"] == 64
assert Path(parent["command"][0]).is_file()
assert not (QUEUE / (JOB + ".launch.json")).exists()

if WORK.exists():
    # Preserve the unused preparation from the CPU loader path-type issue.
    assert not (ART/"train.log").exists() and not (ART/"RESUME_INIT.json").exists()
    assert not (ART/"resume.pt").exists() and not (ART/"CPU_RESUME_PREFLIGHT.json").exists()
    assert read(ART/"BUDGET.json")["completed_model_steps"] == ORIGIN*BATCH
    assert sha(WORK/"inputs/resume_parent.pt") == PARENT_SHA
    rejected=WORK.with_name(JOB+".unregistered_cpu_check")
    assert not rejected.exists()
    WORK.rename(rejected)
WORK.mkdir()
ART.mkdir()
for name, digest in parent["transfer_manifest"].items():
    rel = Path(name)
    assert not rel.is_absolute() and ".." not in rel.parts
    original = source / rel
    assert sha(original) == digest, name
    new = WORK / rel
    new.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, new)
    assert sha(new) == digest, name

import types
adapter = types.ModuleType("adapt_resume_source")
exec(compile(ADAPTER, "adapt_resume_source.py", "exec"), adapter.__dict__)
trainer = WORK / "train_entry.py"
trainer.write_text(adapter.continuation_source(trainer.read_text()))
(WORK / "resume_state.py").write_bytes(RESUME_STATE)
shutil.copyfile(checkpoint, WORK / "inputs/resume_parent.pt")
assert sha(WORK / "inputs/resume_parent.pt") == PARENT_SHA
assert not (ART / "resume.pt").exists()

added = (TARGET - ORIGIN) * BATCH
total = TARGET * BATCH
auth = dict(authorized=True, user_instruction="继续训练一下吧 得3000w",
            cumulative_step_cap=CAP, added_planned_model_steps=added,
            interpretation="Continue the completed 2,998,272-step lineage to 30M cumulative")
experiment = read(WORK / "EXPERIMENT.json")
assert experiment["initialization"] == "random_model_empty_adam"
experiment.update(id=JOB, initialization="resume_full_adam_rng",
                  parent_checkpoint=PARENT_SHA, origin_iteration=ORIGIN, parent_job=SOURCE_ID,
                  continuation_scene_seed=(experiment["training_seed"]*100000+ORIGIN+1) % 2**32,
                  authorized_model_step_cap=CAP, authorization=auth)
experiment["batch"].update(rounds=TARGET, planned_model_steps=total, max_optimizer_updates=TARGET*256)
save(WORK/"EXPERIMENT.json",experiment)
ledger.update(authorized_model_step_cap=CAP)
save(ART/"BUDGET.json",ledger)

changed={"train_entry.py","EXPERIMENT.json","resume_state.py","inputs/resume_parent.pt"}
pins={}
for p in WORK.rglob("*"):
    if not p.is_file() or ART in p.parents:
        continue
    name=str(p.relative_to(WORK))
    if p.suffix==".py":
        compile(p.read_bytes(),str(p),"exec")
    pins[name]=sha(p)
assert all(pins[k]==v for k,v in parent["transfer_manifest"].items() if k not in changed)
assert set(pins)-set(parent["transfer_manifest"]) == {"resume_state.py","inputs/resume_parent.pt"}

# Exercise the actual source composition before scheduling any GPU work.
tree=ast.parse(trainer.read_text())
transform=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="adapt_trainer")
namespace={}
exec(compile(ast.Module(body=[transform],type_ignores=[]),str(trainer),"exec"),namespace)
effective=namespace["adapt_trainer"]((WORK/"trainer_parent.py").read_text())
compile(effective,str(WORK/"trainer_parent.py"),"exec")
assert "next_obs, infos = envs.reset(seed=_CONTINUATION_SCENE_SEED)" in effective
assert "args.alpha* _REFERENCE_ALPHA_ROUNDS" in effective

env={k:v.replace(str(source),str(WORK)).replace(SOURCE_ID,JOB) for k,v in parent["env"].items()}
for name in ("TMPDIR","XDG_CACHE_HOME","TORCH_HOME","CUDA_CACHE_PATH","MPLCONFIGDIR"):
    Path(env[name]).mkdir(parents=True,exist_ok=True)
python=parent["command"][0]
script="""import json, torch
from resume_state import read_parent, ORIGIN, PARENT_UPDATES
state=read_parent('inputs/resume_parent.pt')
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,step=state['step'],iteration=ORIGIN,adam_states=len(state['optimizer']['state']),
                      previous_updates=PARENT_UPDATES,model_tensors=len(state['agent']),cuda_initialized=False)))
"""
check=subprocess.run([python,"-B","-c",script],cwd=WORK,env=dict(os.environ,**{**env,"CUDA_VISIBLE_DEVICES":""}),
                     capture_output=True,text=True,timeout=120)
assert check.returncode==0,check.stderr[-4000:]
cpu=json.loads(check.stdout.strip().splitlines()[-1])
save(ART/"CPU_RESUME_PREFLIGHT.json",cpu)

row=dict(id=JOB,status="queued",hold_reason="",priority=30,priority_tier_requested=2,dependencies=[],
         preferred_gpu=1,allowed_gpus=[0,1],workdir=str(WORK),env=env,
         command=[python,"-B","-u",str(WORK/"fresh_entry.py")],
         log=str(ART/"train.log"),supervisor_log=str(ART/"supervisor.log"),
         resume_checkpoint=str(ART/"resume.pt"),guard_retry=False,automatic_retry=False,
         kind="bounded-training-trial",training_steps=added,max_training_steps=added,
         max_optimizer_updates=(TARGET-ORIGIN)*256,max_runtime_seconds=129600,authorized_model_step_cap=CAP,
         initial_charged_model_steps=ORIGIN*BATCH,model_step_ledger=str(ART/"BUDGET.json"),authorization=auth,
         measured_peak_mib=receipt["observed_peak_mib"],validated_rebuilds=8,evaluation_peak_covered=True,
         measured_reference_scope="Same-host aligned Stack parent, 128 training and 32 evaluation lanes, native rebuilds and final evaluation completed",
         transfer_manifest=pins)
assert row["measured_peak_mib"]==12163 and dispatcher.verified(row)
with (QUEUE/"queue.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    raw=(QUEUE/"queue.jsonl").read_bytes()
    assert not raw or raw.endswith(b"\n")
    assert not any(item["id"]==JOB for item in rows()) and not (QUEUE/(JOB+".launch.json")).exists()
    pending=QUEUE/(JOB+".tmp")
    pending.write_bytes(raw+json.dumps(row).encode()+b"\n")
    pending.replace(QUEUE/"queue.jsonl")

print(json.dumps(dict(id=JOB,status="queued",workdir=str(WORK),parent=sidecar,completed_origin_rounds=ORIGIN,
                      additional_steps=added,target_steps=total,target_rounds=TARGET,cpu_preflight=cpu,
                      inherited_evaluation_cadence=24,preferred_gpu=1)))

