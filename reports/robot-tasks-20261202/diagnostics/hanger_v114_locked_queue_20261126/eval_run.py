import hashlib
import json
import os
import pathlib
from pathlib import Path
import sys
import torch

R = Path(__file__).resolve().parent
os.chdir(R)
sys.path[:0] = [str(R), str(R/"env"), str(R/"env/scripts")]
import entry
entry.install()
cfg = json.loads((R/"launch_config.json").read_text())
assert cfg["seed"] == 1 and cfg["checkpoint"] is None
assert cfg["env_kwargs"]["base_camera_settings"]["fov"] == .7557
src = R/"heldout_frozen.py"
sys.argv = [str(src), "--method","ours","--ckpt",str(R/"best.pt"),str(R/"resume.pt"),
            "--out",str(R/"heldout"),"--seeds",",".join(f"{n}:32" for n in range(930001,930009)),
            "--roi-images","0","--std-json",str(R/"std_camera_dr_v1.json"),"--reconfigure-each-seed"]
exec(compile(src.read_bytes(),str(src),"exec"),dict(__name__="__main__",__file__=str(src),pathlib=pathlib,CFG=cfg))
results = []
for file in sorted((R/"heldout").glob("ours__*.json")):
    row=json.loads(file.read_text())
    assert row["primary_summary"]["episodes"]==256 and len(row["per_seed_summary"])==8
    weight=Path(row["checkpoint"])
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==row["checkpoint_sha256"]
    results.append(dict(checkpoint=weight.name,success_at_end=row["primary_summary"]["success_at_end"],episodes=256,sha256=row["checkpoint_sha256"]))
assert {x["checkpoint"] for x in results}=={"best.pt","resume.pt"}
(R/"RERUN_HELDOUT.json").write_text(json.dumps(results,indent=2))
torch.cuda.synchronize()
sys.stdout.flush();sys.stderr.flush()
os._exit(0)
