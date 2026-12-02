"""Train Ours on the new asset with its measured handle geometry."""
import torch
import h3c_env
import fresh
import grasp_only
from physical import read


def geometry(b):
    center=b._get_handle_query_pos()
    left,right=b.agent.finger1_pad.pose.p,b.agent.finger2_pad.pose.p
    rot=b.handle_link.pose.to_transformation_matrix()[:,:3,:3]
    axis=rot[:,:,0]
    mid=(left+right)/2
    # Credit the middle 80 mm of the usable 100 mm span. Keep a 10 mm margin at each post.
    along=((mid-center)*axis).sum(1).clamp(-.040,.040)
    offset=mid-center-along[:,None]*axis
    ready=grasp_only.closing_readiness(left,right,center+along[:,None]*axis,axis,
                                      b.agent.robot.links_map['gripper_base_link'].pose.p)
    return offset.norm(dim=1),(offset*rot[:,:,2]).sum(1),ready


def shape_terms(gap,distance):
    near=((.200-distance)/.100).clamp(0,1)
    insertion=((.025-distance)/.020).clamp(0,1)
    desired=.048-(.048-CLOSED_GAP)*insertion
    aperture=1-torch.tanh(25*(gap-desired).abs())
    return dict(reach=2*(1-torch.tanh(12*distance))*(.15+.85*aperture),
                aperture_reward=.50*aperture*near)


if __name__=='__main__':
    CLOSED_GAP=read('grasp_practice.json')['measured_hold_gap_m']
    grasp_only.geometry=geometry
    grasp_only.grasp_state_terms=shape_terms
    fresh.main()
