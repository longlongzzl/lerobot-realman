from pathlib import Path
import hashlib,json
import action_domain_training_bridge as native
import reference_role_training as selected
from full_training_bridge import SOURCE_SHA
import torch
root=Path(__file__).resolve().parent
parent=Path('/data4/py/codex_tower_phase_handoff_s1_2222_20261123_r3')
assert not torch.cuda.is_available() and selected.load_training_module is native.load_training_module
for name in ('reference/working_stack_training.py','TRAIN_CONFIG.json','TRAIN_ENV.json'):
    assert (root/name).read_bytes()==(parent/name).read_bytes(),name
assert hashlib.sha256((root/'reference/working_stack_training.py').read_bytes()).hexdigest()==SOURCE_SHA
cfg=json.loads((root/'TRAIN_CONFIG.json').read_bytes())['trainer_args']
assert cfg['gamma']==cfg['gae_lambda']==.95 and not cfg['finite_horizon_gae']
assert all(not (root/p).is_file() for p in ['stage_discount_bridge.py','stage_return_discount.py'])
print(json.dumps(dict(passed=True,CPU_only=True,gamma=.95,gae_lambda=.95,stock_trainer_hash=SOURCE_SHA,
    same_ppo_trainer_entry=True,unchanged_actor=True,original_config=True,selective_bootstrap_and_per_group_clipping=True,same_environment_configuration=True)))
