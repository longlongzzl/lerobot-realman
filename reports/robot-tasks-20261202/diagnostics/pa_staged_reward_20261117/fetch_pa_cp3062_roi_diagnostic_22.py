"""Put the completed frozen ROI diagnostic artifacts on the project drive."""
import hashlib
import importlib.util
import json
import shlex
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
project = root.parents[1]
out = project / "outputs/PA_CP3062_ROI_DIAGNOSTIC_20261126"
scratch = project / "tmp/pa_cp3062_roi_diagnostic_20261126"
verified = json.loads((root / "poll_pa_cp3062_roi_diagnostic_r2_22_remote_22.json").read_text(encoding="utf-8"))
post = json.loads((root / "render_pa_cp3062_roi_diagnostic_22_remote_22.json").read_text(encoding="utf-8"))
assert verified["rc"] == post["rc"] == 0, (verified["stderr"], post["stderr"])
run = verified["data"]
assert run["status"] == "completed" and run["exit_code"] == 0 and run["lease_status"] == "idle"
assert post["data"]["video_lane_results_exact"]
assert run["trace_sha256"] == post["data"]["files"]["ROI_TRACE.npz"]["sha256"]
out.mkdir(parents=True, exist_ok=True)
scratch.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("remote", root.parent / "stack_deploy_20261031/remote.py")
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
opts = remote.HOSTS["22"]
ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=30",
       "-p", opts["port"], "-b", "192.168.101.41"]
if "key" in opts:
    ssh += ["-o", "IdentitiesOnly=yes", "-i", "C:/Users/86156/.ssh/" + opts["key"]]
if "known" in opts:
    ssh += ["-o", "UserKnownHostsFile=" + str(project / opts["known"])]
shell = ["D:/Program Files/Git/bin/bash.exe", "--noprofile", "--norc", "-c"]
for name, meta in post["data"]["files"].items():
    remote_path = "/home/lpy/claude_exp/pa_cp3062_roi_diagnostic_22_20261126_r2/artifacts/" + name
    partial = scratch / (name + ".part")
    with partial.open("wb") as f:
        cmd = ssh + [opts["user"], "cat -- " + shlex.quote(remote_path)]
        p = subprocess.run(shell + ["exec " + shlex.join(cmd)], stdout=f, stderr=subprocess.PIPE, timeout=90)
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    contents = partial.read_bytes()
    assert len(contents) == meta["bytes"]
    assert hashlib.sha256(contents).hexdigest() == meta["sha256"]
    partial.replace(out / name)
review = dict(run["results"], remote_job=run["id"], baseline_matches_previous_video=True,
              artifact_integrity=post["data"]["files"])
(out / "ROI_RESULT.json").write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(dict(directory=str(out), files=sorted(p.name for p in out.iterdir()))))

