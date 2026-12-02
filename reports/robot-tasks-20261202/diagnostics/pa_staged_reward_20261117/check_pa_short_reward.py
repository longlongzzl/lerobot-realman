import os,subprocess
from pathlib import Path
P=Path('/data-training/zz/claude_robot_rl/out/pa_retry_paired_20261127_r1')
code="""import json,torch,textwrap
from pathlib import Path
from types import SimpleNamespace as NS
s=Path('repair/train.py').read_text()
start=s.index('   pre=retry_latched.clone()')
end=s.index('   simple_reward_rows.append',start)
block=compile(textwrap.dedent(s[start:end]),'actual training reward block','exec')
def test(repair):
 jaw=torch.full((4,2),.91)
 info=dict(grasp_bilateral_contact=torch.tensor([0,1,0,0],dtype=torch.bool),left_object_contact_force=torch.tensor([0.,1.,0.,0.]),right_object_contact_force=torch.tensor([0.,1.,0.,0.]),lift_ever=torch.zeros(4,dtype=torch.bool),finger_center_distance=torch.tensor([.03,.03,.15,.03]),home_height=torch.zeros(4),touching_table=torch.tensor([0,0,0,1],dtype=torch.bool))
 v=dict(torch=torch,c=dict(repair=repair),u=NS(agent=NS(controller=NS(controllers={'gripper':NS(qpos=jaw)}))), info=info, a=torch.ones((4,8)),retry_latched=torch.zeros(4,dtype=torch.bool),empty_streak=torch.zeros(4,dtype=torch.long),retry_samples=0)
 costs=[]
 for t in range(8):
  if t==6:v['a'][0,7]=0
  if t==7:jaw[0]=.91*.60
  v['r']=torch.zeros(4)
  exec(block,v)
  costs.append((-v['r']).tolist())
 assert all(abs(row[0])<1e-6 for row in costs[:5]) and all(not any(row[1:]) for row in costs)
 assert abs(costs[5][0]-(1/3 if repair else 0))<1e-6 and abs(costs[6][0]-(1/6 if repair else 0))<1e-6
 assert costs[7][0]==0 and not v['retry_latched'].any()
 return costs
print(json.dumps(dict(passed=True,control=test(False),repair=test(True))))
"""
res=subprocess.run(['/data-training/zz/claude_robot_rl/envs/maniskill3/bin/python','-Bc',code],cwd=str(P),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
print(res.stdout.decode());assert res.returncode==0,res.stderr.decode()

