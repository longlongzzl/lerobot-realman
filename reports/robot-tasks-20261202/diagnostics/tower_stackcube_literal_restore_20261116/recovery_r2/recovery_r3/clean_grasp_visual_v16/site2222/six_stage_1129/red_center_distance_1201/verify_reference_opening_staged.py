"""Validate original StackCube release scoring, held transport and upper-pair isolation."""
from pathlib import Path
import hashlib,json,runpy,torch
from literal_two_placements import StackCubeTwoPlacements
from runtime_stackcube_reward import transport_reward
from clean_grasp_reward import score_pair
evidence=json.loads(Path('REFERENCE_OPENING_VALIDATION.json').read_bytes())
for n,h in evidence['source']['files'].items():
    assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h
f=runpy.run_path('cpu_reference_parity.py')
env=f['env'];env.physical_a,env.physical_b,env.cube_c=f['a'],f['b'],f['c']
env.agent.is_static=lambda t:torch.zeros(8,dtype=torch.bool)
ab=StackCubeTwoPlacements(env);phase=torch.zeros(8,dtype=torch.bool)
task=dict(phase_current=phase,ca_current=phase,good_current=phase)
r=ab.reward(None,None,task);actual=ab.last_pair_rewards['ab'];facts=ab.ab.evaluate();flag=facts['release_ready']
assert 0<int(flag.sum())<8
frozen=ab.ab.compute_dense_reward(None,None,facts)+2*facts['touching_table'].float()+(~facts['is_cubeA_lifted']).float()+2*facts['goal_cube_toppled'].float()
assert torch.allclose(actual[flag],frozen[flag],atol=2e-6,rtol=0)
mapped=dict(facts,is_cubeA_on_cubeB=facts['cubeA_on_cubeB'])
library=score_pair(ab.ab,None,None,mapped,transport_reward,carry_contrast=False)
assert torch.equal(actual[~flag],library[~flag])
assert torch.allclose(r,actual-2*f['table_touch'].float()) and (ab.last_pair_rewards['ca']==0).all()
# After a held block moves outside the alignment band, the V17 carry law remains in force.
f['a'].pose.p[:,0]+=.06
far=ab.ab.evaluate();assert not far['release_ready'].any()
mapped=dict(far,is_cubeA_on_cubeB=far['cubeA_on_cubeB'])
basis=score_pair(ab.ab,None,None,mapped,transport_reward,carry_contrast=False)
ab.reward(None,None,task)
held=far['is_cubeA_grasped']&~far['touching_table']
assert held.any() and torch.allclose(ab.last_pair_rewards['ab'][held],3+2*(basis[held]-4),atol=2e-6,rtol=0)
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,matched_original_ready=int(flag.sum()),matched_outside=int((~flag).sum()),matched_held_transport=int(held.sum()),full_path_controls=evidence['audit']['steps'],physics_off_gate_changes=evidence['audit']['off_gate_changes'])))
