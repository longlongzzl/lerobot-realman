from pathlib import Path
import json
w=Path('/myhome/lpy/pa_relocated_acquire_first_20261117_r1/mirror/pa_lift_credit_s1_long_7009_20261119_r1')
print([x.name for x in w.iterdir() if x.suffix in ('.py','.json')])
c=json.loads((w/'CONTRACT.json').read_bytes());print({k:c.get(k) for k in ('reward_version','policy','optimizer','update_epochs','learning_rate','training_reward_stage','transition_protocol_id')})
for p in w.glob('*worker*.py'):
 s=p.read_text().splitlines()
 for i,l in enumerate(s):
  if any(t in l for t in ('compute_dense_reward','from ','def reset','install_','pgweights','priority=','agent=Agent')) and i<150:print(i,l[:210])

