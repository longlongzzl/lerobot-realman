"""v4c: debit on failure activation; one v4-scale recovery credit per episode."""
import os
import sys
import torch

class FailureState:
    def __init__(self,n,device):
        self.last=torch.full((n,),-1,dtype=torch.long,device=device)
        self.empty=torch.zeros_like(self.last);self.held=self.empty.clone();self.age=self.empty.clone()
        self.active=torch.zeros(n,dtype=torch.bool,device=device)
        self.prev=self.active.clone();self.falling=self.active.clone();self.paid=self.active.clone()
        self.term=torch.zeros(n,device=device);self.bonus=self.term.clone();self.deposit=self.term.clone()
        self.kappa=float(os.environ.get('STACK_KAPPA','.5'));self.scale=float(os.environ.get('STACK_B_SCALE','1'))
    def reset(self,idx):
        for key in ['empty','held','age','active','prev','falling','paid','term','bonus','deposit']:getattr(self,key)[idx]=0
        self.last[idx]=-1
    def update(self,step,c,grasp,on_b,landed):
        fresh=step!=self.last;consecutive=step==self.last+1
        empty=torch.where((c>=.9)&~grasp&~on_b,torch.where(consecutive,self.empty+1,1),0)
        falling=(self.falling|(self.prev&~grasp))&~grasp&~on_b
        active=(self.active|(empty>=3)|(falling&landed))&~on_b
        started=active&~self.active
        held=torch.where(grasp,torch.where(consecutive,self.held+1,1),0)
        recovered=active&(held>=5)
        age=torch.where(active,self.age+1,0)
        cost=-(.25+.75*(age.float()/20).clamp(0,1))*active.float()*(~grasp).float()
        credit=16*self.scale*torch.pow(torch.full_like(c,.95),-step.float().clamp(0,100))
        bonus=torch.where(recovered&~self.paid,credit,torch.zeros_like(c))
        deposit=torch.where(started,-self.kappa*credit,torch.zeros_like(c))
        values=dict(empty=empty,held=held,age=torch.where(recovered,0,age),active=active&~recovered,
                    prev=grasp,falling=falling&~recovered,paid=self.paid|recovered,
                    term=cost,bonus=bonus,deposit=deposit,last=step)
        for k,v in values.items():setattr(self,k,torch.where(fresh,v,getattr(self,k)))
        return self.term.clone(),self.bonus.clone(),self.deposit.clone()

def install():
    cls=sys.modules['stack_cube_5cm_v44_source'].RM75StackCubeEnv
    original=cls.compute_dense_reward;initialize=cls._initialize_episode
    def init(self,env_idx,options):
        initialize(self,env_idx,options)
        if not hasattr(self,'_retry4'):self._retry4=FailureState(self.num_envs,self.device)
        self._retry4.reset(env_idx)
    def reward(self,obs,action,info):
        base=original(self,obs=obs,action=action,info=info)
        c=(1-self._compute_gripper_open_reward()).clamp(0,1)
        land=(self.cube_a.pose.p[:,2]-self.cube_half_sizes<.006)&(torch.linalg.norm(self.cube_a.linear_velocity,dim=-1)<.05)
        cost,bonus,deposit=self._retry4.update(self.elapsed_steps,c,info['is_cubeA_grasped'].bool(),info['cubeA_on_cubeB'].bool(),land)
        ordinary=~(info['is_cubeA_grasped']|info['release_ready']|info['placed_after_release']|info['success'])
        self._r_v44=base.clone();self._retry3_cost=cost*ordinary.float()+bonus+deposit
        self._retry4_bonus=bonus;self._retry4_deposit=deposit
        return base+torch.where(ordinary,cost-c,torch.zeros_like(c))+bonus+deposit
    cls._initialize_episode=init;cls.compute_dense_reward=reward
    print('STACK_REWARD_INSTALLED version=v4c kappa='+os.environ.get('STACK_KAPPA','.5')+' B_scale='+os.environ.get('STACK_B_SCALE','1')+' discounted_raw=16 ramp_cap=1 budget=1',flush=True)
