"""Read back the saved continuation checkpoint and verify real optimizer progress."""
import hashlib
import io
import json
from pathlib import Path
import time

import torch

root = Path("/myhome/lpy/claude_exp_queue_20261027/stack_capture_aligned_resume_30m_7009_20261130_r1")
art = root/"artifacts"
parent = root/"inputs/resume_parent.pt"
boot = json.loads((art/"RESUME_INIT.json").read_text())
assert boot["model_exact"] and boot["adam_exact"] and boot["rng_states_restored"] == 4
assert boot["optimizer_updates"] == 62464 and boot["next_iteration"] == 245
assert hashlib.sha256(parent.read_bytes()).hexdigest() == boot["parent_checkpoint"]
p = torch.load(parent, map_location="cpu", weights_only=False)
meta = art/"resume.pt.json"
for _ in range(16):
    header=meta.read_bytes()
    body=(art/"resume.pt").read_bytes()
    checkpoint=json.loads(header)
    if hashlib.sha256(body).hexdigest()==checkpoint["sha256"] and meta.read_bytes()==header:
        break
    time.sleep(.2)
else:
    raise RuntimeError("No coherent checkpoint observed")
state=torch.load(io.BytesIO(body), map_location="cpu", weights_only=False)
assert state["iteration"] == checkpoint["iteration"] and state["step"] == checkpoint["step"] > p["step"]
adam=max(int(v["step"]) for v in state["optimizer"]["state"].values())
assert adam==state["budget"]["actual_optimizer_updates"]>boot["optimizer_updates"]
params=state["agent"]
close_delta=float((params["actor_mean.2.weight"][-1]-p["agent"]["actor_mean.2.weight"][-1]).abs().max())
assert close_delta>0
print(json.dumps(dict(checkpoint=checkpoint,restored_from=boot["parent_checkpoint"],
    optimizer_updates=adam,new_updates=adam-boot["optimizer_updates"],new_steps=state["step"]-p["step"],
    gripper_output_weight_delta_max=close_delta,model_and_adam_exact_at_load=True)))
