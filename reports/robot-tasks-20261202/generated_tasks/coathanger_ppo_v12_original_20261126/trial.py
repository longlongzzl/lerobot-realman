"""Run one matched fresh PPO seed using the verified V12 reward."""
import base64
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "diagnostics/hanger_realview_train_20261125"))
import queue_job as control
from build_core import DIGEST, export

JOB = "hanger_ppo_v12_original_realview_s2_2222_20261126_r1"
REMOTE = "/data4/py/hanger_ppo_v12_original_realview_s2_20261126_r1/hanger"
REVISION = "hanger-ppo-v12-original-realview-r1"
HEADER = control.HEADER.replace(repr(control.REMOTE),repr(REMOTE)).replace(
    repr(control.JOB),repr(JOB)).replace(repr(control.REVISION),repr(REVISION))

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def stage():
    from_root = control.CANDIDATE / "runtime/hanger"
    hashes = json.loads((control.CANDIDATE/"runtime_sha256.json").read_text(encoding="utf8"))
    files = {name:(from_root/name).read_bytes() for name in hashes}
    assert {k:digest(v) for k,v in files.items()} == hashes
    audit = json.loads((HERE/"REPLAY.json").read_bytes())
    core = (HERE/"v12_reward_core.py").read_bytes()
    adapter = (HERE/"hanger_reward.py").read_bytes()
    assert audit["passed"] and audit["source_sha256"] == DIGEST and core == export().encode("utf8")
    assert audit["adapter_sha256"] == digest(adapter) and audit["core_sha256"] == digest(core)
    files.update({"hanger_reward.py":adapter, "v12_reward_core.py":core,
                  "entry_once.py":(control.HERE/"entry_once.py").read_bytes()})
    parent = "parent=Path("+repr(control.REMOTE)+")\n"
    contract = control.rpc(HEADER + parent + "print((parent/'BASELINE_CONTRACT.json').read_text())")
    contract.update(id=JOB,reward=REVISION,training_request="另开一条 seed 2，按上一条约 3000 万训练步做同预算对照",
                    scope_choice="paired fresh seed 2; full original V12 measurements and reward on contemporary physical task",
                    historical_source_sha256=DIGEST,effective_reward_sha256=digest(core),adapter_sha256=digest(adapter))
    files["BASELINE_CONTRACT.json"] = json.dumps(contract,ensure_ascii=False,indent=2).encode()
    manifest = {name:digest(raw) for name,raw in files.items()}
    check = """
source=json.loads((parent/'TRANSFER_MANIFEST.json').read_text())
assert set(manifest)-set(source)=={'v12_reward_core.py'} and not set(source)-set(manifest)
assert {k for k in source if source[k]!=manifest[k]}=={'BASELINE_CONTRACT.json','hanger_reward.py'}
assert all(sha(parent/k)==h for k,h in source.items())
"""
    sys.path.insert(0, str(PROJECT/"diagnostics/hanger_ppo_baseline_restore_20261114"))
    from stage2222 import CPU
    cpu = CPU.replace("'old_reward_unmodified':True","'effective_reward':cls._hanger_reward_revision")
    stage_code = control.STAGE.replace("print(json.dumps(out))","""
prior=json.loads((parent/'CPU_PREFLIGHT.json').read_text())
assert prior['cpu_model_digest']==out['cpu_model_digest'] and prior['optimizer_states']==out['optimizer_states']==0
out.update(matched_control_cpu_initialization=True,core_sha256=sha(r/'v12_reward_core.py'),adapter_sha256=sha(r/'hanger_reward.py'))
(r/'CPU_PREFLIGHT.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))""")
    encoded = {k:base64.b64encode(v).decode() for k,v in files.items()}
    return control.rpc(HEADER+parent+"manifest="+repr(manifest)+"\n"+check+"\ncpu="+repr(cpu)+"\nfiles="+repr(encoded)+"\n"+stage_code,timeout=150)

def status():
    more = """
for k in ('NATIVE_V12.json','BASELINE_STAGE_COUNTS.json','BASELINE_COMPLETE.json'):
    if (r/k).exists():out[k]=json.loads((r/k).read_text())
for k in ('EVALUATION_PROGRESS.jsonl','GRASP_LIFT_EVAL.jsonl'):
    if (r/k).exists():
        records=[json.loads(l) for l in (r/k).read_text().splitlines() if l.strip()]
        out[k]=records[-8:]
if 'INITIALIZATION.json' in out:
    prior=json.loads((Path(CONTROL)/'INITIALIZATION.json').read_text())
    out['matched_initial_weights']=out['INITIALIZATION.json']['model_digest']==prior['model_digest']
if (r/'runs').is_dir():
    out['checkpoints']=[p.relative_to(r).as_posix() for p in (r/'runs').glob('*.pt')]
print(json.dumps(out))
""".replace("Path(CONTROL)", "Path("+repr(control.REMOTE)+")")
    return control.rpc(HEADER+control.STATUS.replace("print(json.dumps(out))",more))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stage":
        result = stage()
    elif mode == "register":
        result = control.rpc(HEADER+control.REGISTER)
    elif mode == "status":
        result = status()
    else:
        raise ValueError(mode)
    (HERE/(mode.upper()+".json")).write_bytes((json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode())
    summary = {k:v for k,v in result.items() if k not in ("train_log_tail","NATIVE_GATE.json","INITIALIZATION.json")}
    print(json.dumps(summary,ensure_ascii=False))
