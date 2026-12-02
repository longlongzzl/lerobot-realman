"""Matched visual PPO experiment that changes only the initial action-mean readout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def initialize(source, out):
    import torch
    initial=torch.load(source, map_location="cpu", weights_only=True)
    weights=initial["actor_mean.2.weight"]
    bias=initial["actor_mean.2.bias"]
    assert weights.shape==(8,512) and bias.shape==(8,)
    # The previous layer is Tanh, so each row's L1 norm bounds its residual action.
    # Keep each learned row direction and keep the original learned exploration variance.
    bound=weights.abs().sum(-1)+bias.abs()
    limit=weights.new_tensor([.25]*7+[.10])
    scale=(limit/bound.clamp_min(1e-8)).clamp(max=1)
    candidate=dict(initial)
    candidate["actor_mean.2.weight"]=weights*scale[:,None]
    candidate["actor_mean.2.bias"]=bias*scale
    candidate["actor_mean.2.bias"][-1]-=.65
    residual=candidate["actor_mean.2.weight"].abs().sum(-1)
    lo=candidate["actor_mean.2.bias"]-residual
    hi=candidate["actor_mean.2.bias"]+residual
    assert min(lo[:7])>=-.251 and max(hi[:7])<=.251 and lo[-1]>=-.751 and hi[-1]<=-.549
    changed=[k for k in initial if not torch.equal(candidate[k],initial[k])]
    assert sorted(changed)==["actor_mean.2.bias","actor_mean.2.weight"]
    ck=out/"initial_readout.pt"
    torch.save(candidate,ck)
    import hashlib
    report=dict(source=str(source),parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        changed=changed,mean_min=lo.tolist(),mean_max=hi.tolist(),exploration_std=initial["actor_logstd"].exp().tolist(),
        saved_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    (out/"readout.json").write_text(json.dumps(report,indent=2))
    return ck

def worker():
    import train_home_policy as hp
    task,kwargs,original=hp.prepare()
    ck=initialize(original,hp.OUTPUT)
    hp.ROUNDS=48
    hp.train(task,kwargs,ck)

def launch():
    import fcntl
    import shutil
    import run_home_pilot as guard
    base=json.loads((ROOT/"current.json").read_text())
    ref=Path(base["run"])
    results=[json.loads(l) for l in (ref/"evaluation.jsonl").read_text().splitlines()]
    evidence=json.loads((ref/"approach_probe/approach_diagnosis.json").read_text())["summary"]
    assert max(x["policy_steps"] for x in results)>=57600 and evidence["closed_outside_50mm"]==16
    assert evidence["stable_grasp"]==0 and evidence["within_50mm"]==0
    out=ROOT/"out/readout_48"
    out.mkdir(exist_ok=True)
    with (out/"only_one.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original=guard.smi
        def devices(q,table="gpu"):
            rows=original(q,table)
            if table=="gpu" and q.startswith("index,uuid") and base["status"]=="train":
                return [r for r in rows if int(r[0])!=base["gpu_index"]]
            return rows
        guard.smi=devices
        st=guard.reserve()
        st.update(status="train",pid=os.getpid(),task="full table readout initialization comparison",run=str(out))
        lease=guard.LEASES/("gpu%d_pour_home_readout_20261201"%st["gpu_index"])
        lease.mkdir(exist_ok=True)
        def save():guard.write(lease/"owner.json",st);guard.write(out/"status.json",st)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=st["gpu_uuid"],POUR_OUTPUT=str(out),TMPDIR=str(ROOT/"tmp"),
            OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1",
            NO_ALBUMENTATIONS_UPDATE="1",NVIDIA_TF32_OVERRIDE="0",MPLCONFIGDIR=str(ROOT/"tmp/mpl"))
        try:
            with (out/"train.log").open("x") as log:
                proc=subprocess.Popen([sys.executable,"-Bu",__file__,"worker"],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                st["worker_pid"]=proc.pid;save()
                while proc.poll() is None:
                    used=sum(int(m) for pid,m in original("pid,used_memory","compute-apps") if pid==str(proc.pid) and m.isdigit())
                    st["peak_mib"]=max(st.get("peak_mib",0),used);save()
                    if used>guard.BUDGET or shutil.disk_usage(ROOT).free<5*2**30:
                        proc.terminate();proc.wait();raise RuntimeError("comparison resource budget")
                    time.sleep(4)
                if proc.returncode:raise RuntimeError(f"worker exit {proc.returncode}")
            assert "PILOT_FINISHED" in (out/"train.log").read_text(errors="replace")[-16384:]
            st["status"]="completed"
        except BaseException as e:
            st.update(status="failed",error=repr(e));raise
        finally:
            st["worker_pid"]=None;save();guard.write(lease/"owner.json",dict(st,status="idle"))

if __name__=="__main__":
    if sys.argv[-1]=="worker":worker()
    else:launch()
