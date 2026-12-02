"""Dense task feedback from the reset home, with the existing physical success predicate."""
import torch
from side_grip import side_grip_quality, excess_support_penalty
from grasp_band import held_lift_reward
from pregrasp_cost import pregrasp_reward

def task_reward(x,status):
    ds=x['dock_scale']
    approach=pregrasp_reward(x)
    pair=status['pair']
    held=held_lift_reward(x,status,approach)
    lateral=torch.hypot(x['throat_x'],x['throat_y'])
    alignment=torch.exp(-13*lateral)
    up=x['up'].clamp(0,1)
    wide_axis=x['width_align'].clamp(0,1)
    entry_ready=torch.exp(-38*lateral)*up.pow(4)*wide_axis.pow(3)
    inside=(x['depth']/(.056*ds)).clamp(0,1)*entry_ready
    desired_depth=-.020+.076*entry_ready
    height_fit=torch.exp(-22*(x['depth']/ds-desired_depth).abs())
    transport=7.5+1.5*alignment+1.15*up+.75*up*wide_axis+.8*height_fit+2.2*inside
    support_ratio=x['object_table']/x['remote_weight_n']
    # Reduce side-grasp credit smoothly when the two fingers press the body into the table.
    side=side_grip_quality(x)*((5.-support_ratio)/3.5).clamp(0.,1.)
    reward=torch.where(pair,approach+side*(held-approach),approach)
    reward=torch.where(pair & (status['phase']>=2) & (x['object_table']<.02),reward+side*(transport-reward),reward)
    reward=torch.where(status['seated'],14.+.06*status['stable_steps'].clamp(max=10),reward)
    reward=torch.where(status['success'],17.,reward)
    return reward-1.8*x['bad'].float()-.35*excess_support_penalty(x)
