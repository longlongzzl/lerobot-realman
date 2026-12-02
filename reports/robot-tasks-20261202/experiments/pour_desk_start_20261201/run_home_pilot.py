"""Select an available GPU on 7001, run the startup checks and the bounded pilot."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
LEASES=Path("/home/lpy/claude_gpu_leases")
OUT=ROOT/"out"
ATTEMPT=OUT/("run_"+time.strftime("%Y%m%dT%H%M%S"))
BUDGET=9500

def smi(query, table="gpu"):
    output=subprocess.check_output(["nvidia-smi","--query-"+table+"="+query,"--format=csv,noheader,nounits"],text=True)
    return [[x.strip() for x in line.split(",")] for line in output.splitlines()]

def reserve():
    rows=smi("index,uuid,memory.total,memory.used")
    others=smi("gpu_uuid,pid,used_memory,process_name","compute-apps")
    for index,uuid,total,used in sorted(rows,key=lambda x:int(x[3])):
        if int(used)+BUDGET+1536>int(total):
            continue
        jobs=[dict(pid=int(r[1]),mib=r[2],process=r[3]) for r in others if r[0]==uuid]
        reserved=[]
        for p in LEASES.glob("gpu"+index+"_*/owner.json"):
            try: owner=json.loads(p.read_text())
            except (ValueError,OSError):continue
            state=str(owner.get("status","")).lower()
            if state.startswith(("reserve","starting","launching","admitted")):
                reserved.append(p.parent.name)
        if reserved: continue
        if shutil.disk_usage(ROOT).free<5*2**30: raise RuntimeError("training volume below 5 GiB free")
        return dict(gpu_index=int(index),gpu_uuid=uuid,shared_with=jobs,initial_free_mib=int(total)-int(used),budget_mib=BUDGET)
    raise RuntimeError("No GPU fits the pilot headroom")

def write(p,data):
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)

def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ATTEMPT.mkdir()
        status=reserve()
        lease=LEASES/("gpu%d_pour_home_full_20261201"%status["gpu_index"])
        lease.mkdir(exist_ok=True)
        status.update(status="starting",task="full table home pour pilot",pid=os.getpid(),run=str(ATTEMPT))
        def save():
            write(lease/"owner.json",status);write(ATTEMPT/"status.json",status);write(ROOT/"current.json",status)
        save()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=status["gpu_uuid"],POUR_OUTPUT=str(ATTEMPT),
                 TMPDIR=str(ROOT/"tmp"),PYTHONDONTWRITEBYTECODE="1",NO_ALBUMENTATIONS_UPDATE="1",
                 OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                 NVIDIA_TF32_OVERRIDE="0",MPLCONFIGDIR=str(ROOT/"tmp/mpl"))
        try:
            for phase in ("preflight","train"):
                with (ATTEMPT/(phase+".log")).open("x") as f:
                    proc=subprocess.Popen([sys.executable,"-B","-u",str(ROOT/"train_home_policy.py"),phase],
                        env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                    status.update(status=phase,worker_pid=proc.pid);save()
                    while proc.poll() is None:
                        rows=smi("pid,used_memory","compute-apps")
                        used=sum(int(m) for p,m in rows if p==str(proc.pid) and m.isdigit())
                        status["peak_mib"]=max(used,status.get("peak_mib",0))
                        if used>BUDGET or shutil.disk_usage(ROOT).free<5*2**30:
                            proc.terminate();proc.wait();raise RuntimeError("pilot resource budget")
                        save();time.sleep(4)
                    if proc.returncode:raise RuntimeError(f"{phase} exited {proc.returncode}")
                marker="NATIVE_PREFLIGHT_PASS" if phase=="preflight" else "PILOT_FINISHED"
                assert marker in (ATTEMPT/(phase+".log")).read_text(errors="replace")[-32768:]
            status["status"]="completed"
        except BaseException as e:
            status.update(status="failed",error=repr(e));traceback.print_exc()
        finally:
            status["worker_pid"]=None;save()
            write(lease/"owner.json",dict(status, status="idle"))
if __name__=="__main__":main()
