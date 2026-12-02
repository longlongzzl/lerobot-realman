"""Exercise the candidate through the same pair composer and eval camera helper as training."""
import hashlib,json,runpy,tempfile
from pathlib import Path
import numpy as np
import torch
from literal_two_placements import StackCubeTwoPlacements
from formal_camera_samples import FormalCameraSamples
torch.set_num_threads(1)
proof=json.loads(Path('HANDOFF_PHYSICS_VERIFICATION.json').read_bytes())
for name,expected in proof['source']['files'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
fixture=runpy.run_path('cpu_reference_parity.py')
env=fixture['env'];env.physical_a,env.physical_b,env.cube_c=[fixture[k] for k in ('a','b','c')]
env.agent.is_static=lambda t:torch.zeros(8,dtype=torch.bool)
force=torch.zeros(8,3);force[:,2]=torch.tensor([.01,.55,.05,.051,.1,.49,.1,0.])
env.scene.get_pairwise_contact_forces=lambda a,b:force
pairs=StackCubeTwoPlacements(env)
phase=torch.tensor([True,False,True,True,False,True,True,False])
info=dict(phase_current=phase,ca_current=torch.zeros_like(phase),good_current=torch.zeros_like(phase))
score=pairs.reward(None,None,info)
prior=pairs.ab._r_v44;raw=pairs.last_pair_rewards['ab'];effective=phase & (force.norm(dim=1)>.05)
assert torch.equal(raw[~effective],prior[~effective]) and (raw[effective]==8).all() and (prior[effective]<8).all()
assert torch.allclose(score,raw+pairs.last_pair_rewards['ca']-2*fixture['table_touch'].float())
force.zero_();second=pairs.reward(None,None,info)
assert torch.equal(pairs.last_pair_rewards['ab'],pairs.ab._r_v44)
assert (score[effective]>second[effective]).all() and torch.equal(score[~effective],second[~effective])
rgb=torch.zeros(32,128,128,3,dtype=torch.uint8);state=torch.arange(32*22).reshape(32,22).float()
action=torch.zeros(32,8);active=torch.ones(32,dtype=torch.bool);log=FormalCameraSamples()
for step in (0,1,4):
    rgb.fill_(step);action[:,7]=step/4
    log.capture(step,dict(rgb_0=rgb,state=state),action,active)
result=torch.arange(32)==15
both=torch.zeros(32,2,dtype=torch.bool);both[12,0]=True
green=torch.zeros_like(both);green[12,1]=True
quality=dict(placement10_flags=both.tolist(),grasp3_flags=green.tolist(),stable_lift4cm10_flags=both.tolist())
with tempfile.TemporaryDirectory(dir='artifacts/cache/tmp') as folder:
    log.finish(folder,82,30002,quality,result.tolist())
    with np.load(Path(folder)/'camera/inputs_0082_30002.npz',allow_pickle=False) as z:
        assert z['lanes'].tolist()==[0,1,15,12] and z['full'].tolist()==[False,False,True,False]
        assert z['tick'].tolist()==[0,4] and z['rgb'].shape==(2,4,128,128,3) and (z['rgb'][0]==0).all() and (z['rgb'][1]==4).all()
        assert np.array_equal(z['state'][0],state[z['lanes']].numpy()) and (z['action'][0,:,7]==0).all() and (z['action'][1,:,7]==1).all()
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,interface='StackCubeTwoPlacements.reward',positive=int(effective.sum()),off_gate=int((~effective).sum()),physics_controls=proof['ticks'],off_gate_physical_changes=proof['unsupported_changes'],immediate_loss_of_support=True,camera_input_and_action_pairing=True)))
