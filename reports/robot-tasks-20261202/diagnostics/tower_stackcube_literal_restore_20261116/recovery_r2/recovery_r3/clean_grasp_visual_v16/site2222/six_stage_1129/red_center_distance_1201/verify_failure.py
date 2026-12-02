"""Replay logged poses and contact flags, then exercise clean lifts and placement in CPU fixtures."""
from pathlib import Path
from types import SimpleNamespace as NS
import json,runpy,torch
from runtime_stackcube_reward import transport_reward
from clean_grasp_reward import score_pair, table_cost
from literal_two_placements import StackCubeTwoPlacements
fixture=runpy.run_path('cpu_reference_parity.py')
records=json.loads(Path('pressure_replay.json').read_bytes())
def batch(fn):return torch.tensor([fn(row) for row in records],dtype=torch.float32)
poses=batch(lambda r:r['poses'])
tcp=batch(lambda r:r['tcp'])
open_frac=batch(lambda r:r['open'])
table=torch.tensor([r['table'] for r in records])
def body(i):
    return NS(pose=NS(p=poses[:,i,:3],q=poses[:,i,3:]),linear_velocity=batch(lambda r:r['v'][i]),angular_velocity=batch(lambda r:r['w'][i]))
pair=NS(cube_a=body(0),cube_b=body(1),cube_half_sizes=torch.full((len(records),),.02),
        target_cuboid_half_height=torch.full((len(records),),.025),agent=NS(tcp=NS(pose=NS(p=tcp))),
        _compute_gripper_open_reward=lambda:open_frac.clone())
info={k:torch.tensor([r[k] for r in records]) for k in ['is_cubeA_grasped','is_cubeA_on_cubeB','success']}
info['touching_table']=table
old=transport_reward(pair,None,None,info)/8
new=(score_pair(pair,None,None,info,transport_reward)-table_cost(table))/8
torch.testing.assert_close(old,batch(lambda r:r['reward']),atol=1e-6,rtol=0)
dirty=table & info['is_cubeA_grasped']
assert dirty.sum()==167 and new[dirty].max()<=0 and torch.isfinite(new).all()
clean=dict(info,touching_table=torch.zeros_like(table))
low=score_pair(pair,None,None,clean,transport_reward)
pair.cube_a.pose.p=pair.cube_a.pose.p.clone();pair.cube_a.pose.p[:,2]+=.06
high=score_pair(pair,None,None,clean,transport_reward)
assert bool((high[dirty]>low[dirty]).all())
env=fixture['env'];env.physical_a,env.physical_b,env.cube_c=fixture['a'],fixture['b'],fixture['c']
both=StackCubeTwoPlacements(env);env.physical_a.pose.p[:,0]+=.13
env.physical_a.pose.p[:,2]=.02
state=torch.zeros(8,dtype=torch.bool)
fixture['table_touch'][0]=True
phase=dict(phase_current=state,ca_current=state,good_current=state)
value=both.reward(None,None,phase)
assert value[0]<=0 and env.agent.is_grasping(env.physical_a)[0] and both.last_pair_rewards['ca'].eq(0).all()
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,steps=len(records),false_grasp_steps=int(dirty.sum()),old_range=[old[dirty].min().item(),old[dirty].max().item()],new_range=[new[dirty].min().item(),new[dirty].max().item()],clean_lift_beats_low_grasp=True,production_pair_routing=True)))
