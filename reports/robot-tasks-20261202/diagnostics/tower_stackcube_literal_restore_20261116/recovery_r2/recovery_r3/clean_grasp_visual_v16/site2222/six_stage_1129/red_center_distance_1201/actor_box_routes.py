"""Expose the existing RGB detector's named box coordinates to the Tower policy."""
import weakref
import torch
from torch import nn
from torch.nn import functional as F

def actor_box_features(detector):
    boxes=detector.last_pred_bboxes_float.detach()
    visible=detector.last_vis.detach()
    if boxes.ndim!=3 or boxes.shape[1:]!=(4,4) or visible.shape!=boxes.shape[:2]:
        raise ValueError('Expected predicted gripper, red, blue and green boxes from the 128-pixel Tower camera')
    y0,x0,y1,x1=boxes.unbind(-1)
    # Detector coordinates already carry the visibility probability.
    return torch.stack(((x0+x1)/128-visible,(y0+y1)/128-visible,(x1-x0)/128,(y1-y0)/128,visible),dim=-1).flatten(1)

def with_actor_boxes(parent):
    if getattr(parent,'uses_named_camera_boxes',False):return parent
    class TowerActorWithBoxes(parent):
        uses_named_camera_boxes=True
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            first=self.actor_mean[0]
            if not isinstance(first,nn.Linear):raise TypeError('Expected an affine policy input layer')
            # Initially every output, action scale and sample agrees with the parent.
            self.box_to_actor=nn.Parameter(first.weight.new_zeros(first.out_features,20))
            owner=weakref.ref(self)
            def add_box_input(module,args,hidden):
                agent=owner()
                detector=agent.feature_net.extractors['rgb_0'].roi_predictor
                features=actor_box_features(detector)
                if features.shape[0]!=hidden.shape[0]:raise ValueError('Camera and actor batch mismatch')
                return hidden+F.linear(features.to(hidden.dtype),agent.box_to_actor)
            first.register_forward_hook(add_box_input)
    return TowerActorWithBoxes
