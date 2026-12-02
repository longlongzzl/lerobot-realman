"""CPU checks for geometry, phase gating, and the predicted box path."""
from types import SimpleNamespace
import torch
from torch import nn

from actor_box_routes import with_actor_boxes
from capture_credit import capture_alignment, capture_credit


def verify_capture():
    center=torch.zeros(5,3)
    axis=torch.tensor([[1.,0.,0.]]*len(center))
    cube=torch.tensor([[0.,0.,0.],[0.,0.,.06],[.04,0.,0.],[0.,0.,0.],[0.,0.,0.]])
    half=torch.full((len(center),),.015)
    align=capture_alignment(center,axis,cube,half)
    zero=torch.zeros_like(align,dtype=torch.bool)
    info=dict(is_cubeA_grasped=torch.tensor([0,0,0,1,0],dtype=torch.bool),
              touching_table=zero.clone(),cubeA_on_cubeB=zero,release_ready=zero)
    info["touching_table"][-1]=True
    closed=capture_credit(align,torch.ones_like(align),torch.zeros_like(align),info)
    opened=capture_credit(align,torch.zeros_like(align),torch.zeros_like(align),info)
    raised=capture_credit(align,torch.ones_like(align),half,info)
    torch.testing.assert_close(align,torch.tensor([1.,0.,0.,1.,1.]))
    assert closed[0]>opened[0] and raised[3]>closed[3] and closed[-1]==0
    assert closed[1]==opened[1]==closed[2]==opened[2]==0.


def verify_box_route():
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor_mean=nn.Sequential(nn.Linear(10,12),nn.Tanh(),nn.Linear(12,8))
            detector=SimpleNamespace(last_pred_bboxes_float=torch.full((2,3,4),36.),
                                     last_vis=torch.ones(2,3))
            self.feature_net=SimpleNamespace(extractors={"rgb_0":SimpleNamespace(roi_predictor=detector)})

    torch.manual_seed(41)
    base=Fixture()
    torch.manual_seed(41)
    agent=with_actor_boxes(Fixture)()
    obs=torch.randn(2,10)
    torch.testing.assert_close(base.actor_mean(obs),agent.actor_mean(obs),rtol=0,atol=0)
    agent.actor_mean(obs).sum().backward()
    assert agent.box_to_actor.grad.abs().sum()>0
