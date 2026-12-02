"""Numerical and production-routing checks for the single AB carry reward edit."""
import json
import runpy
import torch
from clean_grasp_reward import score_pair
from literal_two_placements import StackCubeTwoPlacements
from runtime_stackcube_reward import reward, transport_reward

f = runpy.run_path('cpu_reference_parity.py')
ab = f['ab']
a,b=ab.cube_a,ab.cube_b
a.pose.p[:,0]=torch.tensor([.13,.09,.045,.023,.015,.12,.10,.12])+b.pose.p[:,0]
a.pose.p[:,2]=torch.tensor([.100,.100,.100,.100,.072,.020,.10,.10])
clean=torch.tensor([1,1,1,1,1,1,0,1],dtype=torch.bool)
on=torch.tensor([0,0,0,0,1,0,0,0],dtype=torch.bool)
table=torch.tensor([0,0,0,0,0,0,0,1],dtype=torch.bool)
s=dict(f['info'],is_cubeA_grasped=clean,is_cubeA_on_cubeB=on,touching_table=table,success=torch.zeros_like(on))
s['release_ready']=torch.zeros_like(on)
old=score_pair(ab,None,None,s,transport_reward)
new=score_pair(ab,None,None,s,transport_reward,carry_contrast=True)
assert (new[:4].diff()>0).all()
torch.testing.assert_close(new[:4].diff(),2*old[:4].diff(),atol=1e-6,rtol=0)
torch.testing.assert_close(new[[4,6,7]],old[[4,6,7]],rtol=0,atol=0)
assert old[5] > new[5] >= 2 and old[:4].max() < 5
env=f['env']
env.physical_a,env.physical_b,env.cube_c=a,b,f['c']
pairs=StackCubeTwoPlacements(env)
phase=dict(phase_current=torch.ones_like(on),ca_current=on,good_current=on)
pairs.reward(None,None,phase)
for p,key,fn,contrast in ((pairs.ab,'ab',transport_reward,True),(pairs.ca,'ca',reward,False)):
    facts=p.evaluate()
    if key=='ca':
        facts=dict(facts,cubeA_on_cubeB=on,release_ready=on & facts['robot_touching_cubeA'] & ~facts['goal_cube_toppled'],placed_after_release=on & ~facts['robot_touching_cubeA'] & ~facts['goal_cube_toppled'])
        facts['success']=facts['placed_after_release'] & facts['cubeA_is_stable'] & facts['robot_static'] & on
    facts=dict(facts,is_cubeA_on_cubeB=facts['cubeA_on_cubeB'])
    expected=score_pair(p,None,None,facts,fn,carry_contrast=contrast)
    torch.testing.assert_close(expected,pairs.last_pair_rewards[key])
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,matched_height_xy_cm=[13,9,4.5,2.3],before=(old[:4]/8).tolist(),after=(new[:4]/8).tolist(),CA_unchanged=True,unheld_placed_table_unchanged=True)))
