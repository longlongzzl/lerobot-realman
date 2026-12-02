from pathlib import Path
import base64
import subprocess

d=Path(__file__).resolve().parent
s=(d.parent/'pen_truebox_ppo_20261129/short.py').read_text()
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
rep('eval_pen_oracle_transfer_2222_20261130_r1','eval_pen_redo_weights_2222_20261201_r1')
rep('A.mkdir(parents=True,exist_ok=True)',"assert not W.exists(); A.mkdir(parents=True)")
rep("cfg['id']=W.name;", "cfg['id']=W.name;cfg['transfer_model']=str(main/'artifacts/latest.pt');cfg['transfer_hash']=sha(main/'artifacts/latest.pt');second=B/'pen_redo_grasp_20261201_r1/artifacts/latest.pt';assert sha(second)=='0032f75cb27e36f6532d871209674cf2d25812e1c9c880bbfc600e91d2881bb7';cfg['second']=str(second);")
rep('seed=223011,scene_seeds=[223011]','seed=26120111,scene_seeds=[26120111]')
rep('Frozen prepared-grasp PPO with segmentation boxes','Fresh matched ordinary reset of baseline versus last saved wide-exploration PPO')
rep('ordinary clean-stable ever and end-held count; aligned prefix lanes diagnostic','ordinary clean stable lift held through final observation')
rep("list(W.glob('*.py'))+[W/'ADMISSION.json',ck,","list(W.glob('*.py'))+[W/'ADMISSION.json',ck,second,")
probe="""import torch,json,numpy as np
from pilot_observer import Observer as Base
from ab_eval import evaluate
from quality import Quality
class Finished(Exception):pass
class Observer(Base):
 @torch.no_grad()
 def start(self,agent,opt,envs,vec):
    assert opt is None
    cfg=json.loads((self.work/'ADMISSION.json').read_text())
    u=vec.unwrapped
    init=type(u)._initialize_episode
    total=0
    for step,path in [(8194304,cfg['transfer_model']),(8210688,cfg['second'])]:
        cp=torch.load(path,map_location='cpu',weights_only=False)
        assert cp['steps']==step
        agent.load_state_dict(cp['model'],strict=True)
        agent.eval()
        try:evaluate(self,agent,vec,step)
        finally:type(u)._initialize_episode=init
        with np.load(self.dir/('eval_'+str(step)+'_26120111.npz')) as a:
            for lane in range(16):
                q=Quality(26120111,lane)
                for t in range(300):
                    row={k:a['original_'+k][t,lane].item() for k in ('is_grasped','robot_pen_force','gripper_closed_fraction','grasp_target_dist','approach_down_score','tcp_jaw_to_pen_perp_score','arm_touching_table','self_coll','finger_table_force','pen_center_z','pen_lower_tip_z','success')}
                    row.update(pen_pose=a['original_pen'][t,lane].tolist(),post_step=t>0)
                    q.observe(t-1,row)
                total+=int(q.result()['clean_stable_lift_retained'])
    torch.cuda.synchronize();vec.close();envs.close()
    from short_eval_2222 import PROTOCOL_FIELDS
    protocol=json.loads((self.work/'PROTOCOL.json').read_text())
    self.write('NATIVE_REPORT.json',dict(**{k:protocol[k] for k in PROTOCOL_FIELDS},episodes=32,successes=total,env_closed=True,cuda_synchronized=True,passed=True))
    raise Finished()
"""
# Load each large array once before the per-lane Quality loop.
probe=probe.replace("with np.load(self.dir/('eval_'+str(step)+'_26120111.npz')) as a:","with np.load(self.dir/('eval_'+str(step)+'_26120111.npz')) as source:\n            a={k:source[k] for k in source if k.startswith('original_') and k not in ('original_video','original_mean')}")
a=s.index("p=W/'research_probe.py'");b=s.index("(W/'native.py')",a)
s=s[:a]+"""p=W/'ab_eval.py'
v=rep(p.read_text(),'[223011,223022]','[26120111]')
v=rep(v,"modes=['original','shift_x' if num%2==0 else 'shift_y']","modes=['original']")
p.write_text(v)
"""+ "(W/'research_probe.py').write_bytes(__import__('base64').b64decode("+repr(base64.b64encode(probe.encode()).decode())+"))\n"+s[b:]
compile(s,'stage','exec')
ssh=['D:/Program Files/Git/usr/bin/ssh.exe','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','2222','py@166.111.86.36']
subprocess.run(ssh+['/usr/bin/python3 -'],input=s.encode(),check=True)
