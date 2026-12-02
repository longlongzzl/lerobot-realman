"""Run the frozen trainer and its independent evaluation on the assigned GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name):
    return json.loads((ROOT / name).read_text())

def lower_lr():
    # Same ladder and three-unhealthy-round trigger as the frozen Ours-A recipe.
    path = ROOT / "resume.pt"
    assert read("resume.pt.json")["sha256"] == sha(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["low"] >= 3 and state["global_step"] < 30013440
    rates = [3e-4, 1e-4, 3e-5, 1e-5, 3e-6]
    old = state["args"]["learning_rate"]
    new = rates[rates.index(old)+1]
    assert all(key in state for key in ("agent","optimizer","python_rng","numpy_rng","torch_rng","cuda_rng"))
    backup = ROOT / ("resume.before_lr_" + str(state["iteration"]) + ".pt")
    if not backup.exists():os.link(path, backup)
    state["args"]["learning_rate"] = new
    for group in state["optimizer"]["param_groups"]:
        assert group["lr"] == old
        group["lr"] = new
    state["low"] = state["healthy"] = 0
    tmp = ROOT / "resume.adjusted.tmp"
    torch.save(state,tmp)
    del state
    digest = sha(tmp)
    meta = read("resume.pt.json")
    with (ROOT/"lr_transitions.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(step=meta["step"],before=meta["sha256"],after=digest,old=old,new=new))+"\n")
    meta["sha256"] = digest
    tmp.replace(path)
    (ROOT/"resume.pt.json").write_text(json.dumps(meta))

def train():
    claimed=ROOT/"FRESH_CLAIM.json"
    if not os.environ.get("B1_RESUME_META") and not claimed.exists():
        assert not any((ROOT/n).exists() for n in ("resume.pt","best.pt","COMPLETE.json"))
        with claimed.open("x") as stream:
            json.dump({"seed":1,"checkpoint":None,"pid":os.getpid()},stream)
    elif not os.environ.get("B1_RESUME_META"):
        raise RuntimeError("Existing attempt without scheduler recovery metadata")
    for reduction in range(5):
        if (ROOT/"COMPLETE.json").exists():break
        rc = subprocess.call([sys.executable,"-B","-u",str(ROOT/"hanger_entry_a2.py")])
        if rc == 0:break
        if rc != 1 or reduction == 4:raise SystemExit(rc)
        if not (ROOT/"health.jsonl").exists() or not (ROOT/"resume.pt.json").exists():raise SystemExit(rc)
        last=[json.loads(l) for l in (ROOT/"health.jsonl").read_text().splitlines()][-3:]
        if len(last)!=3 or any(x["healthy"] for x in last) or last[-1]["global_step"]!=read("resume.pt.json")["step"]:raise SystemExit(rc)
        lower_lr()
        os.environ.pop("B1_RESUME_META",None)
    assert read("COMPLETE.json")["global_step"] == 30013440

if __name__ == "__main__":
    train()
    subprocess.run([sys.executable,"-B","-u",str(ROOT/"eval_run.py")],check=True)
