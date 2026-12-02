"""Read back a coherent scratch checkpoint and compare its actor with model zero."""
import hashlib
import io
import json
from pathlib import Path
import time
import torch

torch.set_num_threads(2)
root=Path('/myhome/lpy/claude_exp_queue_20261027/stack_capture_aligned_fresh_7009_20261127_r1/artifacts')
initial=root/'random_model0.pt'
meta=root/'resume.pt.json'
weights=root/'resume.pt'
proof=json.loads((root/'RANDOM_INIT.json').read_text())
assert proof['parent_checkpoint'] is None and proof['model_steps']==proof['adam_states']==0
assert hashlib.sha256(initial.read_bytes()).hexdigest()==proof['sha256']
for _ in range(20):
    raw=meta.read_bytes()
    data=weights.read_bytes()
    if raw==meta.read_bytes() and hashlib.sha256(data).hexdigest()==json.loads(raw)['sha256']:
        break
    time.sleep(.2)
else:
    raise RuntimeError('No coherent checkpoint after twenty reads')
info=json.loads(raw)
a=torch.load(initial,map_location='cpu',weights_only=True)
checkpoint=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
b=checkpoint['agent']
assert a.keys()==b.keys()
assert info['step']==checkpoint['step'] and info['iteration']==checkpoint['iteration']
assert all(bool(torch.isfinite(value).all()) for value in b.values())
torch_steps=[int(v['step']) for v in checkpoint['optimizer']['state'].values()]
assert max(torch_steps)==checkpoint['budget']['actual_optimizer_updates']
actor_max=max(float((b[k]-a[k]).abs().max()) for k in a if k.startswith('actor_mean.'))
grip_max=float((b['actor_mean.2.weight'][-1]-a['actor_mean.2.weight'][-1]).abs().max())
assert actor_max>0 and grip_max>0 and max(torch_steps)>0
assert torch.count_nonzero(a["box_to_actor"])==0 and torch.count_nonzero(b["box_to_actor"])>0
print(json.dumps(dict(proof=proof,checkpoint=info,updates=max(torch_steps),actor_delta_max=actor_max,
                      gripper_output_weight_delta_max=grip_max)))



