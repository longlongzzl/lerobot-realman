"""Dense task feedback from the reset home, with the existing physical success predicate."""
import torch

def task_reward(x,status):
    scale=x['scale'];ds=x['dock_scale']
    distance=x['reach']/scale
    xy=x['reach_xy']/scale
    # Farther from the grasp band always costs more, including after first approaching it.
    reach=2.0*torch.exp(-6*distance)+1.2*torch.exp(-24*distance)-2.5*distance.clamp(max=.8)
    vertical_target=.055*(1.-torch.exp(-32*xy))
    position=torch.exp(-19*xy-12*(x['reach_z']/scale-vertical_target).abs())
    jaw=x['jaw_align'].clamp(0,1)
    ready=torch.exp(-38*distance)*jaw.pow(4)
    desired_span=.068-.028*ready
    gap=torch.exp(-45*(x['span']/scale-desired_span).abs())
    approach=reach+position*(.65*jaw+.55*gap)+.50*x['one_side'].float()*torch.exp(-22*distance)
    pair=status['pair']
    lift=((x['height']/scale-.014)/.088).clamp(0,1)
    held=4.4+2.8*lift+.6*(x['object_table']<.02).float()+.15*status['hold_steps'].clamp(max=3)
    lateral=torch.hypot(x['throat_x'],x['throat_y'])
    alignment=torch.exp(-13*lateral)
    up=x['up'].clamp(0,1)
    wide_axis=x['width_align'].clamp(0,1)
    entry_ready=torch.exp(-38*lateral)*up.pow(4)*wide_axis.pow(3)
    inside=(x['depth']/(.056*ds)).clamp(0,1)*entry_ready
    desired_depth=-.020+.076*entry_ready
    height_fit=torch.exp(-22*(x['depth']/ds-desired_depth).abs())
    transport=7.5+1.5*alignment+1.15*up+.75*up*wide_axis+.8*height_fit+2.2*inside
    reward=torch.where(pair,held,approach)
    reward=torch.where(pair & (status['phase']>=2) & (x['object_table']<.02),transport,reward)
    reward=torch.where(status['seated'],14.+.06*status['stable_steps'].clamp(max=10),reward)
    reward=torch.where(status['success'],17.,reward)
    return reward-1.8*x['bad'].float()
