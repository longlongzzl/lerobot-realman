"""20 Hz Pick simulation controller. All action decisions use robot state only."""
import torch
from adapter_base import HomeAdapter, features

MODES = ('original','slow','catchup','rebase_ramp','rebase_smooth','elevated_wire','elevated_rebase')


class CarryHome:
    def __init__(self, adapter_path, mode, device):
        assert mode in MODES
        self.adapter=HomeAdapter(adapter_path,device)
        self.mode=mode
        self.initialized=False

    def reset(self, home, lanes=None):
        # home is the measured seven-axis pose just after reset.
        if not self.initialized:
            self.home=home.clone();self.prev=home.clone();self.start=home.clone()
            self.count=torch.zeros(len(home),device=home.device,dtype=torch.long)
            self.age=self.count.clone();self.tick=self.count.clone()
            self.armed=self.count.bool();self.on=self.count.bool()
            self.arm_age=self.count.clone();self.z0=home[:,0].clone()
            self.last_grip=torch.zeros_like(home[:,0]);self.duration=torch.ones_like(home[:,0])
            self.initialized=True
        mask=torch.ones_like(self.on) if lanes is None else lanes
        self.home[mask]=home[mask];self.prev[mask]=home[mask];self.start[mask]=home[mask]
        for value in (self.count,self.age,self.tick,self.armed,self.on,self.arm_age,self.last_grip,self.z0):
            value[mask]=0
        self.duration[mask]=1.

    @torch.no_grad()
    def step(self,parent,q,drive,gripper_q,tcp_z):
        x=features(q,self.home,drive,q-self.prev,gripper_q,tcp_z,self.last_grip)
        self.count=torch.where(self.adapter.ready(x),self.count+1,0)
        ready=(self.count>=self.adapter.persistence)&(self.tick>=3)
        new_arm=ready & ~self.armed
        self.z0=torch.where(new_arm,tcp_z,self.z0)
        self.armed |= ready
        if self.mode.startswith('elevated'):
            switch=self.armed & ((tcp_z>=self.z0+.08)|(self.arm_age>=30))
        else:
            switch=self.armed
        just=switch & ~self.on
        self.on|=switch
        self.start=torch.where(just[:,None],q,self.start)
        span=(self.home-self.start).abs().amax(-1)
        self.duration=torch.where(just,(1.875*span/.025).ceil().clamp_min(55.),self.duration)
        rebase=just if self.mode in ('rebase_ramp','rebase_smooth','elevated_rebase') else torch.zeros_like(just)
        # Caller applies reference only to the arm controller on the specified lanes,
        # before sending this step's ordinary 8-D command; no articulation state is set.
        reference=torch.where(rebase[:,None],q,drive)
        action=self.adapter.action(self.home,reference)
        if self.mode=='slow':
            action[:,:7]*=.5
        elif self.mode in ('catchup','rebase_smooth','elevated_wire','elevated_rebase'):
            t=((self.age.float()-3.)/self.duration).clamp(0,1)
            s=t*t*t*(10.+t*(-15.+6.*t))
            target=self.start+s[:,None]*(self.home-self.start)
            action[:,:7]=((target-reference)/.05).clamp(-1.,1.)
        result=torch.where(self.on[:,None],action,parent)
        self.prev=q.clone();self.last_grip=result[:,-1].clone()
        self.arm_age+=self.armed.long();self.age+=self.on.long();self.tick+=1
        return result,rebase,just

