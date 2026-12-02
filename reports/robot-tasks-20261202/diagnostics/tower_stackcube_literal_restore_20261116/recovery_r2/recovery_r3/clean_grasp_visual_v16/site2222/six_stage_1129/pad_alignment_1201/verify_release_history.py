"""Exercise parallel early/late handoffs, repeated observations, skipped ticks, partial and full resets."""
import json
import torch
from release_history import ReleaseHistory

clock=torch.zeros(5,dtype=torch.long)
h=ReleaseHistory(clock)
for t in range(13):
    phase=torch.tensor([True,t>=3,t not in (3,6,9),False,t>=2])
    clock[:]=t
    a=h.observe(clock,phase).clone()
    assert torch.equal(h.observe(clock,phase),a)
    assert a.tolist()==[t>=10,t>=12,False,False,t>=11]
h.reset(torch.tensor([0,3]))
clock[:]=13;clock[[0,3]]=0
assert h.observe(clock,torch.zeros(5)).tolist()==[False,True,False,False,True]
for t in range(1,11):
    clock+=1
    a=h.observe(clock,torch.tensor([True,False,True,True,False]))
assert a.all()
clock[1]=0
assert h.observe(clock,torch.zeros(5)).tolist()==[True,False,True,True,True]
h.reset(torch.arange(5))
for i in (1,2,3,6,7,8,9,10,11,12,13,14):
    assert not h.observe(torch.full((5,),i),torch.ones(5)).any()
assert h.observe(torch.full((5,),15),torch.ones(5)).all()
print(json.dumps(dict(passed=True,CPU_only=True,completed_ticks=10,repeated_observations=True,
                      partial_reset=True,elapsed_rollback=True,skipped_ticks_interrupt_run=True)))
