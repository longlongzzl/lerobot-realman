from types import SimpleNamespace as N
import torch,json,hashlib
from literal_stackcube_pair import StackCubePair,source_proof
assert not torch.cuda.is_initialized()
torch.set_num_threads(2);n=8
class Body:
 def __init__(self,z):
  p=torch.zeros(n,3);p[:,2]=z;q=torch.zeros(n,4);q[:,0]=1
  self.pose=N(p=p,q=q,raw_pose=torch.cat((p,q),-1));self.linear_velocity=torch.zeros(n,3);self.angular_velocity=torch.zeros(n,3)
a,b,c=Body(.07),Body(.025),Body(.105)
closed=torch.tensor([.75,.75,.75,.75,0.,0.,.95,.95]);qpos=torch.zeros(n,13);qpos[:,7]=closed*.91
qlim=torch.zeros(1,13,2);qlim[:,:,1]=.91
robot=N(get_qpos=lambda:qpos,get_qlimits=lambda:qlim)
grips={id(a):torch.tensor([1,0,0,0,0,1,0,0],dtype=torch.bool),id(c):torch.zeros(n,dtype=torch.bool)}
touch={id(a):torch.tensor([1,1,0,0,1,1,0,0],dtype=torch.bool),id(c):torch.zeros(n,dtype=torch.bool)}
table=object();table_touch=torch.zeros(n,dtype=torch.bool);table_touch[-1]=True
agent=N(robot=robot,arm_joint_names=list(range(7)),tcp=N(pose=N(p=a.pose.p)),tcp_pos=a.pose.p,is_grasping=lambda body:grips.get(id(body),torch.zeros(n,dtype=torch.bool)),is_static=lambda threshold:torch.ones(n,dtype=torch.bool))
scene=N(get_pairwise_contact_forces=lambda moving,support:torch.zeros(n,3))
env=N(num_envs=n,device=torch.device('cpu'),agent=agent,gripper_links=[],scene=scene,table_scene=N(table=table),rest_qpos=torch.zeros(13),elapsed_steps=torch.ones(n,dtype=torch.long),_get_arm_target_qpos=lambda:torch.zeros(n,7),_compute_contact_mask=lambda links,body:table_touch if body is table else touch.get(id(body),torch.zeros(n,dtype=torch.bool)))
from release_history import ReleaseHistory
env._elapsed_steps=env.elapsed_steps
env._released_lower=ReleaseHistory(env._elapsed_steps)
ab=StackCubePair(env,a,b,.02,.025);ca=StackCubePair(env,c,a,.015,.02)
assert torch.allclose(ab._compute_stack_target_pos()[:,2],torch.full((n,),.07),atol=1e-7)
assert torch.allclose(ca._compute_stack_target_pos()[:,2],torch.full((n,),.105),atol=1e-7)
assert bool(ab.evaluate()['cubeA_on_cubeB'].all()) and bool(ca.evaluate()['cubeA_on_cubeB'].all())
flags=lambda x:torch.tensor(x,dtype=torch.bool)
info=dict(is_cubeA_grasped=flags([1,0,0,0,0,1,0,0]),release_ready=flags([0,1,0,0,1,0,0,0]),placed_after_release=flags([0,0,1,0,0,0,0,0]),success=flags([0,0,0,1,0,0,0,0]),robot_touching_cubeA=flags([1,1,0,0,1,1,0,0]),distance_to_rest_qpos=torch.zeros(n),touching_table=table_touch,is_cubeA_lifted=flags([1,1,1,1,1,0,1,1]),goal_cube_toppled=flags([0,0,0,0,0,0,1,0]),cubeA_on_cubeB=flags([0,1,1,1,1,0,0,0]))
expected=torch.tensor([4.,5.25,8.,9.,6.,3.,.95,.95])
raw=ab.compute_dense_reward(None,None,info);assert torch.allclose(raw,expected,atol=1e-6),(raw,expected)
from literal_stackcube_pair import rns
v4=rns['reward'](ab,None,None,info);expected_v4=torch.tensor([4.,5.25,8.,9.,6.,3.,0.,0.]);assert torch.allclose(v4,expected_v4,atol=1e-6),(v4,expected_v4)
proof=source_proof();assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,proof=proof,CPU_only=True,CUDA_initialized=False,raw_branch_names=['held','release_ready_closed75','placed_released','success','release_ready_open','held_notlifted_penalty','ordinary_toppled_penalty','ordinary_table_penalty'],raw_reward_actual=raw.tolist(),raw_reward_expected=expected.tolist(),deployed_v4c_actual=v4.tolist(),deployed_v4c_expected=expected_v4.tolist(),AB_target_center_z=.07,CA_target_center_z=.105,unmodified_pair_geometry_evaluate_passed=True,scope='Unmodified source AST and eight CPU branch fixtures only. Does not prove policy learning, physical release, three-block composition, or success.',new_Native=0,new_controls=0,new_Adam=0,new_training_activated=False,task_complete=False)))
