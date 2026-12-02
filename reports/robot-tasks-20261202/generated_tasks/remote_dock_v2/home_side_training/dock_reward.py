"""The same 20 Hz stage and progress calculations are used in training and trace audits."""
import torch


class DockProgress:
    def __init__(self,n,device):
        self.count=torch.zeros(n,dtype=torch.long,device=device)
        self.stable=self.count.clone()
        self.phase=self.count.clone()
        self.last=self.count.clone()-1
        self.best=torch.zeros(n,device=device)
        self.reward=self.best.clone()

    def reset(self,idx):
        for t in (self.count,self.stable,self.phase,self.best,self.reward): t[idx]=0
        self.last[idx]=-1

    def step(self,step,x):
        now=step!=self.last
        valid=x['pair'] & ~x['bad']
        count=torch.where(valid,self.count+1,0)
        self.count=torch.where(now,count,self.count)
        close=self.count>=3
        old=self.phase.clone()
        p=torch.where((old==0)&close,1,old)
        lifted=valid & (x['object_table']<.02) & (x['height']>.048*x['scale'])
        p=torch.where((old==1)&lifted,2,p)
        entry=(x['depth']>.043*x['dock_scale']) & (x['throat_x'].abs()<.009*x['dock_scale']) & (
            x['throat_y'].abs()<.012*x['dock_scale']) & (x['up']>.94)
        p=torch.where((old==2)&valid&entry,3,p)
        seated=(p>=3)&entry&x['settled']&(x['support']>.08)&(x['object_table']<.02)&~x['hand']&~x['bad']
        self.stable=torch.where(now,torch.where(seated,self.stable+1,0),self.stable)
        succeeded=self.stable>=10
        p=torch.where((p==3)&succeeded,4,p)
        self.phase=torch.where(now,p,old)
        reach=torch.exp(-18*x['reach'])
        near=torch.exp(-40*x['reach'])
        # Partial credit for touching a single side only when the hand is near the grasp band.
        approach=reach+.35*near*x['jaw_align']+.25*near*x['one_side'].float()
        lift=((x['height']/x['scale']-.014)/.095).clamp(0,1)
        tip_xy=torch.hypot(x['throat_x'],x['throat_y'])
        align=torch.exp(-15*tip_xy)
        over=(x['up'].clamp(0,1)*align)
        depth=(x['depth']/(.056*x['dock_scale'])).clamp(0,1)
        quality=approach+valid.float()*(.45+1.6*lift)
        quality=torch.where((p>=2)&valid,3.6+1.5*align+over+1.6*over*depth,quality)
        best=torch.maximum(self.best,quality)
        # First-passage increments prevent accumulating rewards by camping or cycling the gripper.
        r=1.4*(best-self.best)+(p>old).float()*torch.where(p==4,9.,2.)
        r-=.06*x['bad'].float()+.003
        r=torch.where(step==0,0.,r)
        self.reward=torch.where(now,r,self.reward)
        self.best=torch.where(now,best,self.best)
        self.last=step.clone()
        return dict(pair=valid,hold_steps=self.count.clone(),lift=lifted,insert_geometry=entry,seated=seated,
                    stable_steps=self.stable.clone(),phase=self.phase.clone(),success=succeeded,
                    stage_reward=self.reward.clone())
