"""Analytic geometry tests on the same collision faces as the GPU reward."""
import json
from types import SimpleNamespace as NS
import torch
from pad_fixture import attach_fingers
from grasp_alignment import closing_geometry, rotate, rotation


def verify():
    n=7
    tcp=torch.zeros(n,3);tcp[:,2]=.032
    jaw=torch.zeros(n,13);agent=NS()
    attach_fingers(agent,tcp,jaw)
    left=agent.finger1_link.pose.raw_pose
    right=agent.finger2_link.pose.raw_pose
    cube=torch.zeros(n,7);cube[:,2]=.020;cube[:,3]=1
    half=torch.full((n,),.020)
    cube[1,0]=.085        # Both pads on one side.
    cube[2,1]=.050        # Beside the swept finger width.
    cube[3,2]=-.025       # Below both tips.
    left[4:,0]=.0255+.016
    right[4:,0]=-.0255-.016
    half[5:]=.015
    cube[6,3]=.92387953;cube[6,6]=.38268343  # Rotated cube cannot fit this gap.
    dist,ok,retain=closing_geometry(left,right,cube,half)
    assert ok.tolist()==[True,False,False,False,False,True,False],ok
    assert torch.isfinite(dist).all() and (dist[1:4]>dist[0]).all()
    # Rotate the whole assembly by 90 degrees about world z.
    def turn(p):
        out=p.clone()
        out[:,0]=-p[:,1];out[:,1]=p[:,0]
        w,x,y,z=p[:,3:].unbind(-1)
        out[:,3:]=torch.stack((w-z,x-y,y+x,z+w),1)*(.5**.5)
        return out
    d2,ok2,r2=closing_geometry(turn(left),turn(right),turn(cube),half)
    assert torch.equal(ok,ok2) and torch.equal(retain,r2) and torch.allclose(dist,d2,atol=1e-6)
    return dict(passed=True,CPU_only=True,centered_red=True,one_sided_rejected=True,
                beside_rejected=True,high_rejected=True,width_sensitive=True,rotated_cube_checked=True,
                world_rotation_equivariant=True)
if __name__=='__main__':print(json.dumps(verify()))
