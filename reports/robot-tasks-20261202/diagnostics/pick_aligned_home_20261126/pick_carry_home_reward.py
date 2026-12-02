"""Physical grasp, lift and single-episode held HOME reward."""
import torch


class CarryHomeTracker:
    def __init__(self,n,device):
        self.last=torch.full((n,),-1,device=device,dtype=torch.long)
        self.count=torch.zeros_like(self.last)
        self.ever=self.count.bool()
        self.event=self.count.bool()

    def reset(self,indices):
        self.last[indices]=-1
        self.count[indices]=0
        self.ever[indices]=False
        self.event[indices]=False

    def update(self,tick,valid):
        fresh=tick>self.last
        previous=torch.where(tick==self.last+1,self.count,0)
        count=torch.where(valid,previous+1,0)
        self.count=torch.where(fresh,count,self.count)
        first=(self.count>=10)&~self.ever
        self.event=torch.where(fresh,first,self.event)
        self.ever|=first
        self.last=torch.where(fresh,tick,self.last)
        return self.count>=10,self.ever.clone(),self.event.clone()


def home_bonus(pair_stable, height, arm_error_mean, first_home):
    """A small direction signal starts at stable grasp and grows with clearance."""
    height_fraction=(torch.nan_to_num(height,nan=0.)/.04).clamp(0,1)
    quality=torch.exp(-2*torch.nan_to_num(arm_error_mean,nan=100.))
    carrying=6*(.1+.9*height_fraction)*quality
    return torch.where(pair_stable,carrying+8*first_home.float(),torch.zeros_like(carrying))
