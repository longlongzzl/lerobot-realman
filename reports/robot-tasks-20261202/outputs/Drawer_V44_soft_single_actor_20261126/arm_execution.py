"""Bound V44's incremental arm commands using the measured arm and a grasp workspace."""
import torch


class EndPull:
    """End a pull-only run at the measured opening, with a bounded fallback on a missed handle."""
    def __init__(self, measured):
        self.reason=torch.zeros(len(measured),device=measured.device,dtype=torch.long)
        self.held_position=measured.clone()
        self.rejected_ticks=torch.zeros_like(self.reason)

    def apply(self, raw, target, measured, home, bounds, grip_q, grasped, extension):
        allowed=bounded_arm_action(raw,target,measured,home,bounds,'envelope')
        limited=(allowed[:,:7]-raw[:,:7].clamp(-1,1)).abs().amax(1)>.05
        self.rejected_ticks=torch.where(limited,self.rejected_ticks+1,0)
        reached=grasped.reshape(-1) & (extension.reshape(-1)>=.060)
        new_reason=torch.where(reached,1,torch.where(self.rejected_ticks>=4,2,0))
        new=(self.reason==0)&(new_reason!=0)
        self.held_position=torch.where(new[:,None],measured,self.held_position)
        self.reason=torch.where(new,new_reason,self.reason)
        stop=self.reason!=0
        arm=((self.held_position-target)/.05).clamp(-1,1)
        grip=(-grip_q.reshape(-1,1)/.05).clamp(-1,1)
        return torch.where(stop[:,None],torch.cat((arm,grip),dim=1),allowed)


def bounded_arm_action(raw, target, measured, home, bounds, mode):
    """Preserve the gripper; change only commands which increase a tracking or workspace excursion."""
    if mode == 'native':
        return raw
    delta = .05 * raw[:, :7].clamp(-1, 1)
    # A blocked joint can accumulate target increments on successive control ticks.
    lower,upper = measured-.12,measured+.12
    if mode == 'envelope':
        lower,upper = home+bounds[0],home+bounds[1]
    elif mode == 'workspace':
        lower = torch.maximum(lower, home + bounds[0])
        upper = torch.minimum(upper, home + bounds[1])
    elif mode != 'tracking':
        raise ValueError(mode)
    # If a contact pushed the robot outside a limit, permit inward motion without a step jump.
    room = torch.where(delta >= 0, upper-target, target-lower).clamp_min(0)
    ratio = torch.where(delta.abs()>1e-7, room/delta.abs().clamp_min(1e-7), 1.).clamp(0,1)
    # Preserve the requested direction. Clipping individual joints can create a lateral sweep.
    action = raw.clone()
    action[:, :7] = (delta/.05)*ratio.amin(dim=1, keepdim=True)
    return action
